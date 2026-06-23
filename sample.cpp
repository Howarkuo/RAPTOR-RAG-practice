#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cmath>

using namespace std;

// ==========================================
// Data Structures
// ==========================================

struct Chunk {
    string text;
    vector<float> embedding;
    int token_size = 0;
};

struct Node {
    string text;
    vector<float> embedding;
    int token_size = 0;
    bool is_summary = false;
    vector<Node*> children;
};

struct Tree {
    int num_layers;
    vector<vector<Node*>> layers;
};

// Mock GMM class to ensure section 4 compiles
class MockGMM {
public:
    MockGMM(int k) {}
    void fit(const vector<vector<float>>& data) {}
    double get_total_log_likelihood() { return -500.0; } // Dummy log-likelihood
};

// ==========================================
// Math & Core Utilities
// ==========================================

float dotProduct(const vector<float>& a, const vector<float>& b) {
    float sum = 0.0f;
    size_t size = min(a.size(), b.size());
    for (size_t i = 0; i < size; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Dummy embedding generator: creates simple frequency-based vector lengths
vector<float> embed(const string& text) {
    vector<float> v;
    // Let's create a 3-dimensional dummy embedding vector based on string properties
    v.push_back(static_cast<float>(text.length()) / 100.0f);
    v.push_back(static_cast<float>(count(text.begin(), text.end(), 'e')) / 10.0f);
    v.push_back(static_cast<float>(count(text.begin(), text.end(), 't')) / 10.0f);
    return v;
}

// Simple text splitter that breaks document by lines/paragraphs
vector<Chunk> splitDocuments(const vector<string>& documents) {
    vector<Chunk> chunks;
    for (const string& doc : documents) {
        if (doc.empty()) continue;
        Chunk c;
        c.text = doc;
        c.token_size = static_cast<int>(doc.length() / 4); // rough token estimation
        c.embedding = embed(doc);
        chunks.push_back(c);
    }
    return chunks;
}

// ==========================================
// 1. Basic RAG Implementation
// ==========================================

string LLM(const string& query, const vector<Chunk>& chunks) {
    string answer = "Answer generated based on context:\n";
    for (const auto& chunk : chunks) {
        answer += "-> [" + chunk.text.substr(0, 60) + "...]\n";
    }
    return answer;
}

string _RAG(const vector<string>& documents, const string& query, int k) {
    vector<Chunk> chunks = splitDocuments(documents);
    vector<float> query_embedding = embed(query);
    vector<pair<Chunk*, float>> scores;
    
    for (auto& chunk : chunks) {
        float score = dotProduct(query_embedding, chunk.embedding);
        scores.push_back({&chunk, score});
    }
    
    sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    
    vector<Chunk> top_k_chunks;
    for (int i = 0; i < k && i < static_cast<int>(scores.size()); i++) {
        top_k_chunks.push_back(*scores[i].first);
    }
    
    return LLM(query, top_k_chunks);
}

// ==========================================
// 2. RAPTOR-RAG Tree Traversal Method
// ==========================================

vector<Node*> TraverseTree(Tree& tree, const vector<float>& query, int k) {
    if (tree.layers.empty()) return {};
    
    vector<Node*> current = tree.layers[0]; // Start at top layer (Root level summaries)
    vector<Node*> result;
    
    for (int layer = 0; layer < tree.num_layers; layer++) {
        vector<pair<float, Node*>> scores;
        for (Node* node : current) {
            float score = dotProduct(query, node->embedding);
            scores.push_back({score, node});
        }
        
        sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        
        current.clear();
        for (int i = 0; i < k && i < static_cast<int>(scores.size()); i++) {
            current.push_back(scores[i].second);
            result.push_back(scores[i].second);
        }
    }
    return result;
}

// ==========================================
// 3. RAPTOR-RAG Collapse Tree Method
// ==========================================

void flattenTree(Node* node, vector<Node*>& flat) {
    if (node == nullptr) return;
    flat.push_back(node);
    for (Node* child : node->children) {
        flattenTree(child, flat);
    }
}

vector<Node*> collapsedTree(Node* root, const vector<float>& query, int max_tokens) {
    vector<Node*> flat_tree;
    flattenTree(root, flat_tree);
    
    vector<pair<Node*, float>> top_nodes;
    for (Node* node : flat_tree) {
        float score = dotProduct(query, node->embedding);
        top_nodes.push_back({node, score});
    }
    
    sort(top_nodes.begin(), top_nodes.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    
    vector<Node*> result;
    int total_tokens = 0;
    for (auto& item : top_nodes) {
        Node* node = item.first;
        if (total_tokens + node->token_size < max_tokens) {
            result.push_back(node);
            total_tokens += node->token_size;
        }
    }
    return result;
}

// ==========================================
// 4. BIC Cluster Selection
// ==========================================

double computeBIC(double log_likelihood, int num_clusters, int dimensions, int num_samples) {
    double total_weights = num_clusters - 1;
    double total_means = num_clusters * dimensions;
    double total_covariances = num_clusters * (dimensions * (dimensions + 1) / 2.0);
    double k = total_weights + total_means + total_covariances;
    
    double n = static_cast<double>(num_samples);
    return -2.0 * log_likelihood + k * std::log(n);
}

int selectOptimalClusterCount(vector<vector<float>>& reduced_embeddings, int max_clusters) {
    int best_k = 1; 
    double min_bic = 1e18; 
    int n = reduced_embeddings.size();       
    if (n == 0) return 1;
    int d = reduced_embeddings[0].size();    
    
    for (int k = 1; k <= max_clusters && k <= n; k++) {
        MockGMM gmm(k);
        gmm.fit(reduced_embeddings);
        double log_likelihood = gmm.get_total_log_likelihood();
        double bic = computeBIC(log_likelihood, k, d, n);
        if (bic < min_bic) {
            min_bic = bic; 
            best_k = k;
        }
    }
    return best_k;
}

// ==========================================
// Main Execution
// ==========================================

int main() {
    // 1. Read input from sample.txt
    ifstream infile("sample.txt");
    if (!infile.is_open()) {
        cerr << "Error: Could not open sample.txt! Creating a quick fallback mockup file..." << endl;
        ofstream outfile("sample.txt");
        outfile << "The wife of a rich man fell sick, and left behind her only daughter.\n"
                << "The stepmother arrived and brought two cruel daughters with her.\n"
                << "Cinderella had to perform heavy labor from morning to night.\n"
                << "The King ordered a massive festival lasting three days to choose a bride.\n"
                << "Birds helped Cinderella extract lentils from the gray fireplace ashes.\n"
                << "The prince only danced with her, repeating: 'This is my partner.'\n";
        outfile.close();
        infile.open("sample.txt");
    }

    vector<string> documents;
    string line;
    while (getline(infile, line)) {
        if (!line.empty()) {
            documents.push_back(line);
        }
    }
    infile.close();

    cout << "--- Loaded " << documents.size() << " paragraphs/sentences from sample.txt ---\n\n";

    // 2. Run standard RAG pipeline
    string query = "Who helped Cinderella pick lentils from the ashes?";
    int top_k = 2;
    
    cout << "Query: \"" << query << "\"\n";
    string answer = _RAG(documents, query, top_k);
    
    cout << "\n==========================================" << endl;
    cout << answer;
    cout << "==========================================" << endl;

    return 0;
}

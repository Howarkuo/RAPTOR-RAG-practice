# Recursive Abstractive Processing For Tree-Organized Retrieval  

![Screenshot 2026-06-19 at 3.35.54 PM](https://hackmd.io/_uploads/r1qvWuMMfe.png)

| Retrieval Method | Mechanism | Computing Resource Impact |
| :--- | :--- | :--- |
| **Collapsed Tree** | Flattens all nodes (leaf nodes/chunks + all recursive summary nodes across all layers) into a single flat vector index. Retrieval is done via a single standard k-NN (Cosine/Dot Product) search across the entire pool. | **Lower CPU/GPU overhead per query.**<br><br>It behaves exactly like traditional Naive RAG but with a larger corpus of text (chunks + summaries), completely avoiding multi-step graph navigation. |
| **Tree Traversal** | Starts at the root/top layer nodes, selects the best matching summaries, moves down to their child nodes, and recursively navigates down the tree to find the most relevant information. | **Higher computational cost.**<br><br>It requires multiple sequential layers of embedding comparisons and conditional logic to traverse the tree pathing, making it slower and more complex to execute per query. |

### Summary Checklist to Complete RAPTOR:
[x] Naive RAG Baseline

[x] Collapsed Tree Retrieval

[ ] Node Clustering (UMAP + GMM +BIC)

[ ] Recursive Layer Summarization (Building the tree layers from bottom to top)
```
document -> split into chunks -> embed chunks -> UMAP dimensionality reduction -> 
Guassian Mixture Model clustering -> 
Select best cluster number by Bayesian Information Crieterion -> 
allow overlapping cluster membership ->
LLM summarizes each cluster -> summary nodes become next layer -> repeat recursively ->
root summary node -> query embedding -> TreeTraverse retrievel -> top relevant summaries + chunks 
```

## 0 Tree Traversal Basis
for binary tree
- Inorder, preorder, postorder traversal
### 0.1 Hierarchical Traversal / Breadth First Search
![image](https://hackmd.io/_uploads/ry9z9UfzMl.png)

```c++
// construct tree node structure //
#include <stdio.h>
#include <stdlib.h>

#define MAX_QUEUE_SIZE 100

typedef struct tree_node{
    char data;
    struct tree_node* left_child;
    struct tree_node* right_child;
} tree_node;

typedef tree_node* tree_pointer;

//level-order traversal

void level_order(tree_pointer ptr)
{
    int last = -1, front = -1
    tree_pointer queue[MAX_QUEUE_SIZE];
    
    if (!ptr) 
        return;
    queue[++last]= ptr; // add root//
    while (last != front)
    {
        ++front;
        if (queue[front])
        {
        printf("%c ", queue[front] -> data);
        //print out first element in queue//
        
        if (queue[front]-> left_child){
        queue[++last] = queue[front] -> left_child;
        
        }
        if (queue[front]-> right_child){
        queue[++last] = queue[front] -> right_child;
        
        }
        
        
        }
    
    }
    
    

}


```
![Screenshot 2026-06-21 at 12.09.43 AM](https://hackmd.io/_uploads/rJG8j44MGx.png)


## 1. Naive Retrieval Augmented Generation
```c++
/*
Documents -> Array of Chunk Structures -> for-loop for similarity -> sort -> pick the first kth -> send to llm

*/
#include <iodstream>
#include <vector>
#include <string>
#include <algorithm>

using namespace std;

struct Chunk{
    string text;
    vector <float> embedding;
};

//Dot product//

float dotProduct(
    const vector<float>& a,
    const vector<float>& b)
    
    {
    float sum = 0.0f;
    
    for (int i =0; i < a.size(); i++)
    {
        sum += a[i]* b[i];
    }
    return sum;
    }
)

//split documents//
// chunks <- split (documents) //

// e.g. 1 document 1 chunk//

vector<Chunk> splitDocuments(
    const vector<string>& documents
)
    vector<Chunk> chunks;
    
    for (const string& doc : documents)
    {
        Chunk c;
        c.text = doc;
        chunks.push_back(c);
    }
    
    return chunks;
    
//embedding function//

// chunk_embedd <- embed(chunks)//
// query_embed <- embed(query)//

// api: openai BGE/BAAI General Embedding) models , E5 (Microsoft) , Instructors (HKU) //

vector<float> embed(
    const string& text
)
{
    vector<float> v;
    
    v.push_back(text.length());
    
    return v;
}
    
    
// LLM //

string LLM(
    const string& query, 
    const vector<Chunkl>& chunks
)
{
    string answer ="Answer based on : \n";
    for (const auto& chunk : chunks)
    {
        answer += chunk.text + "\n";
    }
    return answer;
}

// RAG //

string _RAG(
    const vector<string>& documents, 
    const string7 query, int k)
    {
    // split documents
    for (auto& chunk: chunks)
    {
        chunk.embedding = embed(chunk.text);
        
    }
    // embed (query)
    
    vector <float> query_embedding= embed(query);
    // scores =[]
    
    vector <pair<Chunk* , float >> scores ;
    
    // score = dot_product(..)//
     for (auto& chunk: chunks)
    {
        float score = 
        dotProduct (
        query_embedding,
        chunk.embedding);
        
        scores.push_back(
        {&chunk, score});
        
    }
    // sort (scores)// 
    
    sort (
    scores.begin(),
    scores.end(),
    [](const auto& a, const auto&b)
    {
        return a.second > b.second;
    }
    // top_k_chunks //
    
    vector<Chunk> top_k_chunks;
    
    for (int i =0; 
        i< k && i< scores.size();
        i++
    )
    {
        top_k_chunks.push_back（
        *scores[i].first
        ）;
    }
    // llm(query, top_k_chunks)
    
    string answer = 
        LLM(query, top_k_chunks);
    return answer;
    
    )
    
    
    
    }

)

// usage 

int main()
{
    vector<string> documents = {
    "abc.."};
    string query ="abc?";
    string answer = _RAG(documents, query, 2);
    cout << answer << endl;
    
    return 0;
    
    
    }


}

```


## 2.1 RAPTOR-RAG Tree Traversal Method

```c++
//recursive abstractive processing for tree-organized retrieval//
/* reminder: Tree& tree is accepting the original Tree object directly be its alias 
reference: tree& tree
tree* tree: pointer 
vector holding pointers of nodes
const Node& node_ref: reference operator /alias (dont copy this data, just point to the original thing )

*/


vector<Node*> TraverseTree(    
    Tree& tree,
    Vector＆ query,
    int k
)
{
    vector<Node*> current = 
        tree.layers[0];
        
    vector<Node*> result;
    
    for (int layer =0;
        layer<tree.num_layers;
        layer ++)
        {
            vector<pair<float,Node*>>
                scores;
            for(Node* node : current)
            {
                float score = 
                    DotProduct(
                        query,
                        node-> embedding);
                scores.push_back(
                {score ,node });
            }
            sort (score.begin(),
            score.end(), greater<>);
            current.clear();
            
            for (int i=0; i<k;i++)
            {
                current.push_back(
                    scores[i].second);
                    result.push_back(
                        scores[i].second);
            }
                }
            return result;
    
    }
        


}

/* tree structure organization
Layer 2 (Root/Abstract Summaries)        [ Node* ]       [ Node* ]
                                           / \             / \
Layer 1 (Intermediate Summaries)     [ Node* ] [ Node* ] [ Node* ] [ Node* ]
                                       / \       / \       / \       / \
Layer 0 (Leafs / Original Text)      [Node*][Node*][Node*][Node*][Node*][Node*]
*/

```

![Screenshot 2026-06-21 at 12.10.17 AM](https://hackmd.io/_uploads/HJEuj44fMg.png)
![Screenshot 2026-06-21 at 12.10.37 AM](https://hackmd.io/_uploads/HJOtsVVzfx.png)

## 3. RAPTOR-RAG Collapse Tree Method
```c++
#include <vector>
#include <string>
#include <algorithm>
using namespace std;

//self referral structure : vector <Node*> children - children is  a vector of pointers // 

struct Node{
    string text;
    vector <float> embedding ;
    int token_size;
    vector<Node*> children; 

};

// because a is an alias/reference, a.size() and a[i] is allowed//
// if const vector<float>*a , a pointer needs a-> size() and (*a)[i]
float dotProduct(const vector <float>& a , const vector<float>& b ){
    float sum = 0.0f ;
    
    for (int i =0; i< a.size(); i++){
        sum+= a[i] * b[i];
    
    
    }
    return sum;
}

// flatten the tree//
// Node* child : node -> children - read the current node data and find the connected child nodes  // 
// //
void flattenTree(Node* node, vector<Node*>& flat ){
    if (node == nullptr) return;
    
    flat.push_back(node);
    
    for (Node* child : node -> children) {
        flattenTree(child, flat)
    }
    


}


/* [Root, Summary A, Chunk1 .. ]*/

// collapsed Tree Retrieval //
vector<Node*> collapsedTree (
    Node* root,
    const vector<float>& query,
    int max_tokens)
        vector<Node*> flat_tree;
        flattenTree(root, flat_tree);
        
        vector<pair<Node*, float>> top_nodes;
        
        for (Node* node :flat_tree) {
            float score = dotProdoct(query, node -> embedding );
            
            top_nodes.push_back({node, score});
            
        }
        
        sort ( top_nodes.begin(), top_nodes.end(),
        [](const pair<Node*, float >& a,const pair<Node*, float >& b )){
            return a.second > b.second;
        
        } );
        vector <Node*> result;
        int total_tokens =0;
        
        for (auto & item : top_nodes){
            Node* node = item.first;
            
            if (total_tokens + node -> token_size < max_tokens)
            { result.push_back(node);
              total_tokens += node -> token_size;
            
            
            }
        
        }
        
        return result;
         
    }
    
)
}

```
![Screenshot 2026-06-19 at 3.35.31 PM](https://hackmd.io/_uploads/BkZIW_zGGe.png)

# 4. Select Optimal Cluster Count Using Bayesian Information Crieterion
```c++ 
#include <iostream>
#include <vector>
#include <cmath> // Required for std::log
/**
 * Computes the Bayesian Information Criterion (BIC)
 * * @param log_likelihood The maximized log-likelihood of the GMM model
 * @param num_clusters (M) The number of components/clusters chosen
 * @param dimensions (D) The dimensionality of your reduced embeddings (from UMAP)
 * @param num_samples (n) The total number of embeddings being clustered
 */
double computeBIC( double log_likelihood, int dimensions , int num_samples)
{
// fit GMM with num_clusters, then compute BIC//
double total_weights = num_clusters -1 ;
double total_means = num_clusters* num_dimensions ;
double total_covariances = num_clusters* (dimensions *(dimensions+1)/ 2.0) ;
double k = total_weights + total_means + total_covariances ;

// sample size n
double n = static_cast<double>(num_samples);

// apply BIC formula : -2 ln(L) + k* ln(n)

double bic = -2.0 * log_likelihood + k* std:: log(n);

return bic;




}

int selectOptimalClusterCount ( vector<vector<float>>& reduced_embeddings,int max_clusters ){
int best_k =1; 
double best_bic = 1e18; // high value
int n = reduced_embeddings.size();       // Number of samples
int d = reduced_embeddings[0].size();    // Dimensions (from UMAP)
for (int k=1; k <= max_clusters; k++){
    // GMM gmm(k);
    // gmm.fit(reduced_embeddings);
    double log_likelihood = gmm.get_total_log_likelihood();
    double bic = computeBIC(log_likelihood, k, d, n);
    if (bic < best_bic) {
    min_bic = bic; 
    best_k =k;
    }

}
return best_k
}

```
![Screenshot 2026-06-21 at 12.11.22 AM](https://hackmd.io/_uploads/ryNni44GMx.png)
![Screenshot 2026-06-21 at 12.11.47 AM](https://hackmd.io/_uploads/Sk1RoVNMze.png)
![Screenshot 2026-06-21 at 12.11.57 AM](https://hackmd.io/_uploads/H1OCoV4MMg.png)
![Screenshot 2026-06-21 at 12.12.04 AM](https://hackmd.io/_uploads/H1Jk34VMMl.png)

![Screenshot 2026-06-21 at 12.12.14 AM](https://hackmd.io/_uploads/HktknVNfGg.png)
![Screenshot 2026-06-21 at 12.12.24 AM](https://hackmd.io/_uploads/Hk7x2E4Gze.png)



# 5. Recursive Layer Summarization
```c++
Node* summarizeCluster(
    const vector<Node*>& cluster
) {
    string summary_text =
        LLM_summarize(cluster);

    Node* summary_node = new Node();

    summary_node->text = summary_text;
    summary_node->embedding = embed(summary_text);
    summary_node->children = cluster;
    summary_node->is_summary = true;

    return summary_node;
}

```
# 6. Build Tree Bottom-Up
```c++
vector<Node*> buildTreeLayers(
    vector<Node*> current_layer
) {
    while (current_layer.size() > 1) {
        vector<vector<Node*>> clusters =
            clusterNodes(current_layer);

        vector<Node*> next_layer;

        for (const vector<Node*>& cluster : clusters) {
            Node* summary_node =
                summarizeCluster(cluster);

            next_layer.push_back(summary_node);
        }

        current_layer = next_layer;
    }

    return current_layer;
}

```




# Reference:

- **LCLR 2026**  Sarthi, P., Abdullah, S., Tuli, A., Khanna, S., Goldie, A., & Manning, C. D. (2024). RAPTOR: Recursive abstractive processing for tree-organized retrieval. arXiv preprint arXiv:2401.18059.
- **Geek for Geeks** BIC definition and derivation
-https://www.geeksforgeeks.org/machine-learning/bayesian-information-criterion-bic/

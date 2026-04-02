## Neural Text Classification using TF-IDF + PyTorch ANN

This project implements a neural text classification model for the AG News dataset using a Bag-of-Words approach with TF-IDF features and a fully connected Artificial Neural Network (ANN) in PyTorch.

The primary goal of this project is to build a strong baseline NLP system **without using transformers or RNNs**, while gaining a deeper understanding of PyTorch fundamentals such as custom datasets, batching, and GPU-based training.

The dataset consists of 120,000 training samples and 7,600 test samples across four categories: World, Sports, Business, and Sci/Tech.

### Key Steps:

* Text preprocessing using regex-based cleaning
* Feature extraction using TF-IDF (20,000 features, unigram + bigram)
* Train/validation split for model tuning
* Custom PyTorch Dataset and DataLoader for efficient data handling
* GPU-accelerated training
* Multi-class classification using CrossEntropyLoss

### Model Architecture:

* Input Layer: TF-IDF vector (~20k features)
* Hidden Layers: 512 → 256 neurons with ReLU activation
* Dropout regularization (0.4, 0.3)
* Output Layer: 4 classes

### Results:

* Training Accuracy: ~99%
* Validation Accuracy: ~92%
* Test Accuracy: ~91%
* Macro F1 Score: ~0.91

### Observations:

* The model achieves its best performance on the **Sports** category due to highly distinctive vocabulary.
* Most misclassifications occur between **Business** and **Sci/Tech**, reflecting overlap in real-world terminology.
* Despite mild overfitting, the model generalizes well to unseen data.

This project demonstrates a complete end-to-end NLP pipeline using classical feature engineering and neural networks, and serves as a strong foundation before moving to embedding-based or transformer-based models.

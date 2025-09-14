# ViT + CNN Hybrid for EBHI-SEG Classification and Segmentation

This project implements a **hybrid Vision Transformer (ViT) + CNN architecture** for histopathology image analysis using the [EBHI-SEG dataset](https://github.com/JunMa11/SegLoss/tree/master/datasets/EBHI-SEG). The workflow combines **frequency-domain preprocessing**, **transformer-based patch embeddings**, and **CNN feature learning** to perform **both classification and segmentation**.

---

## Project Structure
- **Preprocessing**  
  - Implements **High-Frequency Balancing with Random Frequency Dropout (HFBA)** to normalize image spectra and improve robustness.  
- **Vision Transformer (ViT)**  
  - Extracts patch embeddings from images.  
  - Each fold in cross-validation trains a small ViT for feature extraction.  
- **CNN on ViT Features**  
  - Reshapes ViT patch embeddings into 2D feature maps.  
  - A CNN learns higher-order representations for both classification and segmentation.  

---

## Key Components
1. **HFBA Preprocessing (`hfba`)**  
   - Balances high-frequency features with random dropout to reduce overfitting.  

2. **Custom Dataset**  
   - Wraps EBHI-SEG dataset with preprocessing and transformations.  

3. **ViT Model (`CustomViT`)**  
   - Uses `timm` Vision Transformer backbone.  
   - Provides both classification output and patch-level features.  

4. **CNN Head (`CNN_on_ViT`)**  
   - Operates on reshaped ViT embeddings.  
   - Produces:
     - **Classification logits**  
     - **Segmentation mask predictions**  

---

## Training Pipeline
1. **K-Fold Cross Validation** (3-fold) on ViT for feature extraction.  
2. **CNN Training** on fused validation features across folds.  
3. **Classification validation** with confusion matrix, per-class metrics, and error rates.  
4. **Segmentation visualization** to inspect predictions vs ground truth.

---

## Results

### Confusion Matrix
Insert confusion matrix here:  

<img width="765" height="663" alt="image" src="https://github.com/user-attachments/assets/ee49a95a-ac9c-48f6-a1db-d8bb543bb223" />


---

### Example Segmentation Output
Insert example visualization here:  

<img width="576" height="432" alt="segmentation example" src="segmentation example" />

---

## Conclusion
The confusion matrix shows **low classification accuracy**, primarily due to **imbalanced class distribution** in the dataset. Certain classes dominate the data, causing the model to bias predictions toward them.  
- **False negatives** are high for underrepresented classes.  
- **False positives** occur frequently when small classes resemble larger ones in texture.  

Despite this, the **ViT + CNN hybrid** demonstrates promising capacity to learn localized features, and segmentation visualizations suggest potential for further refinement with **better data balancing strategies** (e.g., oversampling, weighted loss functions).

---




# Kya Dish Hai? Indian Food Classifier

**Live app:** https://kya-dish-hai-bdqpwclwm8wecfzhqr2f9m.streamlit.app/

A web app that identifies an Indian dish from a photo. Upload a picture or use your camera, and it shows the top 3 guesses with confidence scores.

## What I did
- Used an Indian food image dataset from Hugging Face and selected the 15 dishes with the most training photos.
- Resized the images to 160 x 160 pixels and used the separate train, validation and test sets.
- Applied data augmentation (flip, rotation and zoom).
- Built an image classifier using transfer learning with a frozen MobileNetV2 and a new output layer.
- Used early stopping to limit overfitting.
- Evaluated the model with a classification report and confusion matrix.
- Built the web interface with Streamlit and deployed it on Streamlit Community Cloud.

## Result
Test accuracy: 89.67 %

## Tools
Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, Streamlit, Google Colab, GitHub

## Limitations
The model knows only 15 dishes. It can give a wrong answer for other foods or unclear photos.

## Dataset
kidKrish/enhanced-indian-food-classification (Hugging Face, CC BY 4.0)

## AI assistance
Built with help from Claude (AI assistant).

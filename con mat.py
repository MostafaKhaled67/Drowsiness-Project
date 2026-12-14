import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from keras_preprocessing.image import ImageDataGenerator
from keras.models import load_model


model_path = r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5"
model = load_model(model_path)


dataset_path = r"C:\Users\musta\Desktop\project by transfer learning model\Test-Dataset"
img_size = 224
batch_size = 32

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_data = val_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)


Y_true = val_data.classes
class_labels = list(val_data.class_indices.keys())

Y_pred = model.predict(val_data, verbose=1)
y_pred_classes = np.argmax(Y_pred, axis=1)


cm = confusion_matrix(Y_true, y_pred_classes)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


print(classification_report(Y_true, y_pred_classes, target_names=class_labels))

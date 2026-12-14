
import tensorflow as tf  
import cv2 
import os
import matplotlib.pyplot as plt  
import numpy as np  



img_array = cv2.imread(r"C:\Users\musta\Desktop\project by transfer learning model\Test-Dataset\Close-Eyes\s0001_00056_0_0_0_0_0_01.png", cv2.IMREAD_GRAYSCALE)


plt.imshow(img_array, cmap="gray")


img_array.shape


DataDirectory = r"C:\Users\musta\Desktop\project by transfer learning model\Test-Dataset"

Classes = ["Close-Eyes", "Open-Eyes"]  
for category in Classes:
    path = os.path.join(DataDirectory, category)
    for img in os.listdir(path):
        img_array = cv2.imread(os.path.join(path,img), cv2.IMREAD_GRAYSCALE)
        backtorgb = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        plt.imshow(img_array, cmap="gray")
        plt.show()
        break
    break
        


img_size = 224
new_array = cv2.resize(backtorgb, (img_size, img_size))
plt.imshow(new_array, cmap='gray')  
plt.show()


import os
import cv2

Classes = ["Close-Eyes", "Open-Eyes"] 
DataDirectory = r"C:\Users\musta\Desktop\project by transfer learning model\Test-Dataset"
img_size = 224  

def create_training_Data():
    training_data = []
    count = 0
    max_images_per_class = 100 

    for category in Classes:
        path = os.path.join(DataDirectory, category)
        class_num = Classes.index(category)
        print(f"\n📂 Loading from: {path}")

        image_count = 0
        for img in os.listdir(path):
            if not (img.endswith(".png") or img.endswith(".jpg") or img.endswith(".jpeg")):
                continue

            if image_count >= max_images_per_class:
                break

            try:
                img_path = os.path.join(path, img)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img_array is None:
                    print(f"⚠️ Skipped {img} (unable to read)")
                    continue

                backtorgb = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
                new_array = cv2.resize(backtorgb, (img_size, img_size))
                training_data.append([new_array, class_num])
                image_count += 1
                count += 1

                if count % 100 == 0:
                    print(f"✅ Processed {count} images...")

            except Exception as e:
                print(f"❌ Failed to process image: {img} due to {e}")

    print(f"\n✅ Finished loading {count} images.")
    return training_data


data = create_training_Data()



create_training_Data()



print(len(data))


import random
random.shuffle(data)




X = []
y = []

for features, label in data:  
    X.append(features)
    y.append(label)


X = np.array(X).reshape(-1, img_size, img_size, 3)



X.shape


X = X / 255.0


Y = np.array(y)


import pickle


pickle_out = open("X.pickle", "wb")
pickle.dump(X, pickle_out)
pickle_out.close()  


pickle_out = open("y.pickle", "wb")
pickle.dump(y, pickle_out)
pickle_out.close()  


pickle_in = open("X.pickle", "rb")
X = pickle.load(pickle_in)
pickle_in = open("y.pickle", "rb")
y = pickle.load(pickle_in)


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


model = tf.keras.applications.mobilenet.MobileNet()


model.summary()


base_input = model.layers[1].input



base_output = model.layers[-4].output


Flat_layer = layers.Flatten()(base_output)  
final_output = layers.Dense(1)(Flat_layer)  
final_ouput = layers.Activation('sigmoid')(final_output)  


new_model = keras.Model(inputs = base_input, outputs = final_output)


new_model.summary()


new_model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])


new_model.fit(X, Y, epochs=1, validation_split=0.1)

new_model.save('my_model.h5')


new_model = tf.keras.models.load_model('my_model_Drowsiness.h5')


img_array = cv2.imread(r"C:\Users\musta\Desktop\project by transfer learning model\mrlEyes_2018_01\s0001\s0001_00155_0_0_0_0_0_01.png", cv2.IMREAD_GRAYSCALE)
backtorgb = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
new_array = cv2.resize(backtorgb, (img_size, img_size))

  


X_input = np.array(new_array).reshape(1, img_size, img_size, 3)



X_input.shape


plt.imshow(new_array)


X_input = X_input / 255.0


img= cv2.imread(r"C:\Users\musta\Desktop\project by transfer learning model\mrlEyes_2018_01\s0001\s0001_00155_0_0_0_0_0_01.png", cv2.IMREAD_GRAYSCALE)
img_resized = cv2.resize(img, (52, 52))


img_normalized = img_resized / 255.0


X_input = np.expand_dims(img_normalized, axis=(0, -1))  


prediction = new_model.predict(X_input)


prediction


img = cv2.imread(r"C:\Users\musta\Desktop\project by transfer learning model\Human Expressions, Emotions. Young Attractive Woman with a Sad Face, Looking Depressed and Unhappy Stock Photo - Image of depression, beautiful_ 117693962_files\young-man-feeling-scared-shock(6).jpg")


plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.4, minNeighbors=5)



for (x, y, w, h) in eyes:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)


plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +'haarcascade_eye.xml')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#print(faceCascade.empty())
eyes = eye_cascade.detectMultiScale(gray,1.1,4)
for x,y,w,h in eyes:
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]
    eyess = eye_cascade.detectMultiScale(roi_gray)
    if len(eyes) == 0:
        print("eyes are not detected")
    else:
        for (ex,ey,ew,eh) in eyes:
            eyes_roi = roi_color[ey: ey+eh, ex:ex + ew]


for (ex, ey, ew, eh) in eyes:
    eyes_roi = roi_color[ey:ey+eh, ex:ex+ew]
    break  


faces = face_cascade.detectMultiScale(gray, 1.1, 4)
for (x, y, w, h) in faces:
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(roi_gray)
    for (ex, ey, ew, eh) in eyes:
        eyes_roi = roi_color[ey:ey+eh, ex:ex+ew]
        if eyes_roi.size > 0:
            plt.imshow(cv2.cvtColor(eyes_roi, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()
        break


eyes_roi.shape


final_image= cv2.resize(eyes_roi, (224, 224))
final_image = np.expand_dims(final_image, axis= 0)
final_image = final_image / 255.0



final_image.shape


import cv2
import numpy as np


gray_eye = cv2.cvtColor(eyes_roi, cv2.COLOR_BGR2GRAY)


resized = cv2.resize(gray_eye, (52, 52))


normalized = resized / 255.0


final_image = np.expand_dims(normalized, axis=(0, -1))  


prediction = new_model.predict(final_image)
print("✅ التوقع:", prediction)



print("Shape:", final_image.shape)


from keras.models import load_model

model_path = r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5"
new_model = load_model(model_path)
new_model.summary()












import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint


dataset_path = r"C:\Users\musta\Desktop\project by transfer learning model\Test-Dataset"
img_size = 224
batch_size = 32


train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

train_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)


base_model = MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False, weights='imagenet')
base_model.trainable = False  

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
output = Dense(2, activation='softmax')(x)  
model = Model(inputs=base_model.input, outputs=output)


model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

checkpoint = ModelCheckpoint('my_model.h5', monitor='val_accuracy', save_best_only=True, mode='max')


model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[checkpoint]
)



import cv2
import numpy as np
import time
import winsound
from keras.models import load_model


model = load_model(r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5")


frequency = 2500
duration = 1000
closed_start_time = None


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    status = "No Eyes"
    eyes_detected = False

    for (x, y, w, h) in faces:
        roi_color = frame[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)
        for (ex, ey, ew, eh) in eyes:
            eye_img = roi_color[ey:ey+eh, ex:ex+ew]
            if eye_img.size == 0:
                continue

            try:
                eye_resized = cv2.resize(eye_img, (224, 224))
                eye_resized = eye_resized / 255.0
                eye_resized = np.expand_dims(eye_resized, axis=0)

                pred = model.predict(eye_resized, verbose=0)

                if pred[0][0] > pred[0][1]:
                    label = "Closed"
                    if closed_start_time is None:
                        closed_start_time = time.time()
                    elif time.time() - closed_start_time >= 3:
                        winsound.Beep(frequency, duration)
                        closed_start_time = None
                else:
                    label = "Open"
                    closed_start_time = None

                status = label + " Eyes"
                eyes_detected = True
                color = (0, 255, 0) if label == "Open" else (0, 0, 255)
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                cv2.putText(roi_color, label, (ex, ey-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            except Exception as e:
                pass  

    if not eyes_detected:
        status = "No Eyes Detected"

    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



















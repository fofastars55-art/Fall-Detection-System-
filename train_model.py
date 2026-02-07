import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pickle
import warnings
warnings.filterwarnings('ignore')

# إعدادات المشروع
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50  # زيادة الحقب
DATA_PATH = "data/images"
MODEL_PATH = "models/elderly_posture_model.h5"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"

class PostureDetectionModel:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.classes = ['جالس', 'واقف', 'ممدد', 'سقوط']
        
    def create_synthetic_data(self):
        """إنشاء بيانات اصطناعية ذكية"""
        print("🖼️ إنشاء بيانات اصطناعية ذكية...")
        
        images = []
        labels = []
        
        # بيانات وهمية ذكية بناءً على الخصائص الفعلية
        data_configs = {
            'جالس': {  # عريض وقصير
                'height': 150, 'width': 200,
                'color_range': (100, 150),
                'count': 50
            },
            'واقف': {  # طويل وضيق
                'height': 280, 'width': 100,
                'color_range': (120, 160),
                'count': 50
            },
            'ممدد': {  # عريض جداً وقصير
                'height': 100, 'width': 250,
                'color_range': (110, 140),
                'count': 50
            },
            'سقوط': {  # غير منتظم
                'height': 180, 'width': 160,
                'color_range': (90, 130),
                'count': 50
            }
        }
        
        for class_name, config in data_configs.items():
            print(f"📊 إنشاء {config['count']} صورة لـ: {class_name}")
            
            class_dir = os.path.join(DATA_PATH, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            for i in range(config['count']):
                # إنشاء صورة ذكية بناءً على الخصائص
                img = self._create_smart_image(config)
                
                # حفظ الصورة
                filename = os.path.join(class_dir, f'{class_name}_{i}.jpg')
                cv2.imwrite(filename, img)
                
                # تحضير البيانات
                img_normalized = img / 255.0
                images.append(img_normalized)
                labels.append(class_name)
        
        return np.array(images), np.array(labels)
    
    def _create_smart_image(self, config):
        """إنشاء صورة ذكية تمثل الوضعية"""
        height, width = IMG_SIZE, IMG_SIZE
        img = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # رسم الجسم بناءً على الخصائص
        h, w = config['height'], config['width']
        color = np.random.randint(config['color_range'][0], config['color_range'][1], 3)
        
        # حساب موضع الجسم بالصورة
        y_offset = (height - h) // 2
        x_offset = (width - w) // 2
        
        # رسم الجسم
        cv2.rectangle(img, (x_offset, y_offset), (x_offset + w, y_offset + h), tuple(map(int, color)), -1)
        
        # إضافة بعض التفاصيل
        cv2.circle(img, (x_offset + w // 2, y_offset + 20), 15, tuple(map(int, color - 30)), -1)
        
        return img
    
    def load_and_preprocess_data(self):
        """تحميل ومعالجة الصور"""
        print("🖼️ جاري تحميل البيانات...")
        
        # إنشاء بيانات اصطناعية ذكية
        images, labels = self.create_synthetic_data()
        
        print(f"📊 عدد الصور الكلي: {len(images)}")
        
        # تشفير التسميات
        encoded_labels = self.label_encoder.fit_transform(labels)
        encoded_labels = keras.utils.to_categorical(encoded_labels, num_classes=len(self.classes))
        
        # تقسيم البيانات 80% تدريب، 20% اختبار
        X_train, X_test, y_train, y_test = train_test_split(
            images, encoded_labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        print(f"📊 عدد صور التدريب: {len(X_train)} (80%)")
        print(f"📊 عدد صور الاختبار: {len(X_test)} (20%)")
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self):
        """بناء نموذج CNN"""
        print("\n🤖 جاري بناء النموذج...")
        
        base_model = keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights='imagenet'
        )
        
        base_model.trainable = False
        
        self.model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(len(self.classes), activation='softmax')
        ])
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ تم بناء النموذج بنجاح")
    
    def train(self, X_train, X_test, y_train, y_test):
        """تدريب النموذج"""
        print("\n⚡ جاري تدريب النموذج...")
        
        data_augmentation = ImageDataGenerator(
            rotation_range=30,
            width_shift_range=0.3,
            height_shift_range=0.3,
            horizontal_flip=True,
            zoom_range=0.3,
            shear_range=0.2
        )
        
        history = self.model.fit(
            data_augmentation.flow(X_train, y_train, batch_size=BATCH_SIZE),
            epochs=EPOCHS,
            validation_data=(X_test, y_test),
            steps_per_epoch=len(X_train) // BATCH_SIZE,
            verbose=1
        )
        
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test)
        print(f"\n📈 دقة الاختبار: {test_accuracy * 100:.2f}%")
        print(f"📉 خسارة الاختبار: {test_loss:.4f}")
        
        return history
    
    def save_model(self):
        """حفظ النموذج والمشفر"""
        print("\n💾 جاري حفظ النموذج...")
        self.model.save(MODEL_PATH)
        with open(LABEL_ENCODER_PATH, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"✅ تم حفظ النموذج في: {MODEL_PATH}")

def main():
    print("=" * 60)
    print("🏥 نظام تدريب نموذج مراقبة كبار السن")
    print("=" * 60)
    
    detector = PostureDetectionModel()
    
    X_train, X_test, y_train, y_test = detector.load_and_preprocess_data()
    
    detector.build_model()
    
    detector.train(X_train, X_test, y_train, y_test)
    
    detector.save_model()
    
    print("\n" + "=" * 60)
    print("✅ تم إكمال التدريب بنجاح!")
    print("=" * 60)

if __name__ == "__main__":
    main()
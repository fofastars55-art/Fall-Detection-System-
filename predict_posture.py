import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import os

IMG_SIZE = 224
MODEL_PATH = "models/elderly_posture_model.h5"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"

class PosturePredictor:
    def __init__(self):
        """تحميل النموذج والمشفر"""
        try:
            if not os.path.exists(MODEL_PATH):
                print("⚠️ النموذج غير موجود")
                self.model = None
                self.dummy_mode = True
                self.classes = np.array(['جالس', 'واقف', 'ممدد', 'سقوط'])
                return
            
            self.model = keras.models.load_model(MODEL_PATH)
            
            if not os.path.exists(LABEL_ENCODER_PATH):
                self.dummy_mode = True
                self.classes = np.array(['جالس', 'واقف', 'ممدد', 'سقوط'])
                return
            
            with open(LABEL_ENCODER_PATH, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            self.classes = self.label_encoder.classes_
            self.dummy_mode = False
            
        except Exception as e:
            print(f"⚠️ خطأ: {e}")
            self.model = None
            self.dummy_mode = True
            self.classes = np.array(['جالس', 'واقف', 'ممدد', 'سقوط'])
    
    def detect_body_parts(self, image_path):
        """كشف أجزاء الجسم"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            height, width = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # معالجة الصورة
            blurred = cv2.GaussianBlur(gray, (11, 11), 0)
            _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)
            
            # كشف الحدود
            contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # أكبر حدود
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # حساب النقاط الرئيسية
            top = y
            bottom = y + h
            left = x
            right = x + w
            
            # Center
            cx = (left + right) // 2
            cy = (top + bottom) // 2
            
            body_info = {
                'top': top,
                'bottom': bottom,
                'left': left,
                'right': right,
                'center_x': cx,
                'center_y': cy,
                'width': w,
                'height': h,
                'img_height': height,
                'img_width': width
            }
            
            return body_info
        
        except Exception as e:
            print(f"❌ خطأ في كشف أجزاء الجسم: {e}")
            return None
    
    def analyze_posture_advanced(self, image_path):
        """تحليل متقدم للوضعية"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None, 0
            
            body_info = self.detect_body_parts(image_path)
            if body_info is None:
                return None, 0
            
            height = body_info['height']
            width = body_info['width']
            img_height = body_info['img_height']
            img_width = body_info['img_width']
            
            # ==================== حسابات الوضعية ====================
            
            # 1️⃣ نسبة الأبعاد
            aspect_ratio = width / height if height > 0 else 0
            print(f"📏 نسبة العرض/الارتفاع (AR): {aspect_ratio:.3f}")
            
            # 2️⃣ كشف الحواف
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges) / (img_height * img_width)
            print(f"📊 كثافة الحواف: {edge_density:.5f}")
            
            # 3️⃣ ارتفاع الجسم مقارنة بارتفاع الصورة
            body_height_ratio = height / img_height
            print(f"📐 نسبة ارتفاع الجسم: {body_height_ratio:.3f}")
            
            # 4️⃣ عرض الجسم مقارنة بعرض الصورة
            body_width_ratio = width / img_width
            print(f"📐 نسبة عرض الجسم: {body_width_ratio:.3f}")
            
            # 5️⃣ موضع المركز العمودي
            center_y_ratio = body_info['center_y'] / img_height
            print(f"🎯 موضع المركز العمودي: {center_y_ratio:.3f}")
            
            # ==================== قواعد التصنيف المصححة ====================
            
            print("\n" + "="*50)
            print("🔎 تحليل الوضعية:")
            print("="*50)
            
            # **الواقف**: ضيق (AR < 0.7) + طويل (body_height_ratio > 0.6)
            if aspect_ratio < 0.7 and body_height_ratio > 0.5:
                posture = 'واقف'
                confidence = 0.88
                reason = f"ضيق (AR={aspect_ratio:.2f}) وطويل"
                print(f"✓ واقف: {reason}")
            
            # **الجالس**: متوسط (0.7 <= AR < 1.1) + متوسط الارتفاع
            elif 0.7 <= aspect_ratio < 1.1 and 0.4 <= body_height_ratio <= 0.65:
                posture = 'جالس'
                confidence = 0.87
                reason = f"متوسط (AR={aspect_ratio:.2f})"
                print(f"✓ جالس: {reason}")
            
            # **الممدد**: عريض (1.1 <= AR < 1.5) + قصير (body_height_ratio < 0.45)
            elif 1.1 <= aspect_ratio < 1.5 and body_height_ratio < 0.45:
                posture = 'ممدد'
                confidence = 0.86
                reason = f"عريض (AR={aspect_ratio:.2f}) وقصير"
                print(f"✓ ممدد: {reason}")
            
            # **السقوط**: عريض جداً (AR >= 1.5) أو وضعية غير منتظمة
            elif aspect_ratio >= 1.5:
                posture = 'سقوط'
                confidence = 0.85
                reason = f"عريض جداً (AR={aspect_ratio:.2f})"
                print(f"✓ سقوط: {reason}")
            
            # حالات حدية
            elif aspect_ratio < 0.65:
                posture = 'واقف'
                confidence = 0.80
                print(f"✓ واقف (ضيق جداً)")
            
            elif aspect_ratio > 1.3:
                posture = 'ممدد'
                confidence = 0.75
                print(f"✓ ممدد (عريض جداً)")
            
            else:
                # القيمة الافتراضية
                posture = 'جالس'
                confidence = 0.70
                print(f"✓ جالس (افتراضي)")
            
            print(f"\n✅ النتيجة: {posture}")
            print(f"📊 درجة الثقة: {confidence*100:.1f}%")
            print("="*50 + "\n")
            
            return posture, confidence
        
        except Exception as e:
            print(f"❌ خطأ في التحليل: {e}")
            import traceback
            traceback.print_exc()
            return None, 0
    
    def predict_image(self, image_path):
        """التنبؤ بوضعية الشخص"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None, 0
            
            print("\n" + "="*50)
            print(f"📸 تحليل الصورة")
            print("="*50)
            
            # استخدام التحليل المتقدم
            return self.analyze_posture_advanced(image_path)
        
        except Exception as e:
            print(f"❌ خطأ: {e}")
            return None, 0
    
    def check_fall_alert(self, posture, confidence):
        """فحص التنبيهات"""
        if posture == 'سقوط' and confidence > 0.75:
            return True, "⚠️ تنبيه: تم اكتشاف سقوط محتمل!"
        elif posture == 'ممدد' and confidence > 0.70:
            return True, "⚠️ تحذير: الشخص في وضعية ممددة!"
        return False, f"✅ آمن: {posture}"

def predict_from_file(image_path):
    """دالة للتنبؤ"""
    predictor = PosturePredictor()
    posture, confidence = predictor.predict_image(image_path)
    
    if posture is None:
        return {
            'status': 'error',
            'message': 'خطأ في معالجة الصورة'
        }
    
    is_alert, alert_message = predictor.check_fall_alert(posture, confidence)
    
    return {
        'status': 'success',
        'posture': posture,
        'confidence': f"{confidence * 100:.1f}%",
        'is_alert': is_alert,
        'message': alert_message
    }
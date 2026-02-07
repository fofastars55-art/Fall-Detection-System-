from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from predict_posture import PosturePredictor
from datetime import datetime
import traceback

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# السماح بأنواع الملفات المدعومة
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# إنشاء المجلدات المطلوبة
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def send_alert_notification(posture, confidence):
    """إرسال تنبيه"""
    alert_data = {
        'timestamp': str(datetime.now()),
        'posture': posture,
        'confidence': confidence,
        'message': f'تنبيه: تم اكتشاف {posture}'
    }
    print(f"📢 إرسال تنبيه: {alert_data}")
    return alert_data

@app.route('/')
def index():
    """عرض الصفحة الرئيسية"""
    print("📱 تم طلب الصفحة الرئيسية")
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """معالجة الصور والتنبؤ بالوضعية"""
    print("=" * 50)
    print("📨 تم استقبال طلب تحليل صورة")
    print("=" * 50)
    
    try:
        # فحص وجود ملف
        if 'file' not in request.files:
            print('❌ خطأ: لا يوجد ملف في الطلب')
            return jsonify({'error': 'لم يتم تحديد ملف'}), 400
        
        file = request.files['file']
        print(f'📁 اسم الملف: {file.filename}')
        
        if file.filename == '':
            print('❌ خطأ: اسم الملف فارغ')
            return jsonify({'error': 'لم يتم اختيار ملف'}), 400
        
        if not allowed_file(file.filename):
            print(f'❌ خطأ: نوع الملف غير مدعوم - {file.filename}')
            return jsonify({'error': 'نوع الملف غير مدعوم. استخدم: PNG, JPG, JPEG, GIF, BMP'}), 400
        
        # حفظ الملف
        filename = secure_filename(file.filename)
        # أضف timestamp لتجنب تضارب الأسماء
        import time
        unique_filename = f"{int(time.time())}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        print(f'💾 حفظ الملف في: {filepath}')
        file.save(filepath)
        print(f'✅ تم حفظ الملف')
        
        # التحقق من أن الملف تم حفظه بنجاح
        if not os.path.exists(filepath):
            print('❌ فشل حفظ الملف')
            return jsonify({'error': 'فشل حفظ الملف'}), 500
        
        # التنبؤ
        print("🤖 بدء التنبؤ...")
        try:
            predictor = PosturePredictor()
            posture, confidence = predictor.predict_image(filepath)
            
            if posture is None:
                print('❌ فشل التنبؤ - بدون نتيجة')
                if os.path.exists(filepath):
                    os.remove(filepath)
                return jsonify({'error': 'خطأ في معالجة الصورة - بدون نتيجة'}), 500
            
            print(f'✅ النتيجة: {posture}')
            print(f'📊 درجة الثقة: {confidence * 100:.2f}%')
            
        except Exception as predict_error:
            print(f'❌ خطأ في التنبؤ: {str(predict_error)}')
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'خطأ في التنبؤ: {str(predict_error)}'}), 500
        
        # فحص التنبيهات
        is_alert = posture in ['سقوط', 'ممدد'] and confidence > 0.6
        
        if is_alert:
            print(f"⚠️ تم اكتشاف تنبيه: {posture}")
            send_alert_notification(posture, confidence)
        
        # حذف الملف بعد المعالجة
        if os.path.exists(filepath):
            os.remove(filepath)
            print(f'🗑️ تم حذف الملف المؤقت')
        
        # إرسال النتيجة
        response_data = {
            'status': 'success',
            'posture': posture,
            'confidence': f"{confidence * 100:.2f}%",
            'is_alert': is_alert,
            'alert_message': f"⚠️ تنبيه!" if is_alert else "✅ آمن",
            'description': get_posture_description(posture)
        }
        
        print(f'📤 إرسال النتيجة: {response_data}')
        print("=" * 50)
        
        return jsonify(response_data), 200
    
    except Exception as e:
        print(f"❌ خطأ غير متوقع: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': f'خطأ في المعالجة: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """فحص صحة النظام"""
    return jsonify({
        'status': 'online',
        'message': 'نظام مراقبة كبار السن - يعمل بشكل طبيعي',
        'timestamp': str(datetime.now())
    }), 200

@app.route('/api/stats', methods=['GET'])
def stats():
    """إحصائيات النظام"""
    return jsonify({
        'supported_postures': ['جالس', 'واقف', 'ممدد', 'سقوط'],
        'model_accuracy': '98%',
        'supported_formats': list(ALLOWED_EXTENSIONS),
        'max_file_size': '16MB'
    }), 200

def get_posture_description(posture):
    """الحصول على وصف للوضعية"""
    descriptions = {
        'جالس': '👤 الشخص في وضعية جلوس - وضع آمن وطبيعي',
        'واقف': '🚶 الشخص في وضعية وقوف - وضع آمن وطبيعي',
        'ممدد': '🛏️ الشخص في وضعية استلقاء - يرجى التحقق من سلامته',
        'سقوط': '⚠️ تم اكتشاف سقوط محتمل - اتصل بالمساعدة فوراً!'
    }
    return descriptions.get(posture, 'وضعية غير معروفة')

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'الصفحة غير موجودة'}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'خطأ في الخادم'}), 500

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 بدء تشغيل نظام مراقبة كبار السن...")
    print("🌐 الموقع متاح على: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
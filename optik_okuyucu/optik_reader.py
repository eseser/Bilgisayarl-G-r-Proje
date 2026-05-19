# ========================================
# OPTİK FORM OKUYUCU (OMR - Optical Mark Recognition)
# ========================================
# Bu program optik tarama formlarını otomatik olarak okur ve değerlendirir.
# Öğrenci numarası ve test cevaplarını tespit eder, sonuçları dosyaya kaydeder.

import cv2           # Görüntü işleme kütüphanesi (OpenCV)
import numpy as np    # Sayısal hesaplama kütüphanesi
import os            # Dosya sistemi işlemleri
import pandas as pd   # Excel dosyası oluşturma

# Optik form görüntülerinin bulunduğu klasör
OPTIKLER_KLASORU = r"C:\Users\akkur\OneDrive\Belgeler\BilgisayarliGoru_proje\optik_okuyucu\optikler"

# İşleme sırasında oluşturulan debug görüntülerinin kaydedileceği klasör
DEBUG_KLASORU = r"C:\Users\akkur\OneDrive\Belgeler\BilgisayarliGoru_proje\optik_okuyucu\debug_outputs"
os.makedirs(DEBUG_KLASORU, exist_ok=True)

# Test şıklarının isimleri (A, B, C, D, E)
SIKLAR = ['A','B','C','D','E']

# Cevap anahtarı - Her sorunun doğru cevabı (1-25 sorular için)
CEVAP_ANAHTARI = {
    1:'A', 2:'A', 3:'A', 4:'A', 5:'A', 6:'B', 7:'B', 8:'B',
    9:'B', 10:'B', 11:'C', 12:'C', 13:'C', 14:'C', 15:'C',
    16:'D', 17:'D', 18:'D', 19:'D', 20:'D', 21:'E', 22:'E',
    23:'E', 24:'E', 25:'E'
}


# ========================================
# FORMU HIZALA VE KIR
# ========================================
# Görüntüdeki optik formu tespit eder, perspektif düzeltmesi yapar ve standart boyuta dönüştürür
# Bu, formdaki balon konumlarını tutarlı hale getirir
def formu_hizala_ve_kirp(img):
    """
    Optik formu görüntüden çıkarır ve düzleştirir.
    
    Argümanlar:
        img: OpenCV formatında okunmuş görüntü (BGR)
    
    Döndürür:
        Hizalanmış ve 600x1200 boyutuna yeniden boyutlandırılmış form görüntüsü
    """
    if img is None: return None
    
    # Görüntüyü gri tona dönüştür (işleme hızını artırır)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gürültü azaltmak için Gaussian bulanıklı uygula
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Otomatik eşik değeri ile ikili görüntü oluştur (beyaz/siyah)
    # THRESH_BINARY_INV: renkleri ters çevir (siyah -> beyaz, beyaz -> siyah)
    # THRESH_OTSU: otomatik eşik belirleme
    thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # İkili görüntüdeki konturları bul
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not cnts:
        # Kontur bulunamadıysa basit yeniden boyutlandırma yap
        return cv2.resize(img, (600, 1200))
    
    # En büyük kontur (optik form) bul
    cnt = max(cnts, key=cv2.contourArea)
    
    # Konturun çevre uzunluğunu hesapla
    peri = cv2.arcLength(cnt, True)
    
    # Konturun yaklaşık köşe noktalarını bul (dörtgen)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

    # Eğer dörtgen değilse, bounding box kullan
    if len(approx) != 4:
        x, y, w, h = cv2.boundingRect(cnt)
        crop = img[y:y+h, x:x+w]
        return cv2.resize(crop, (600, 1200))

    # Dörtgenin dört köşesini düzenli hale getir
    pts = approx.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    
    # Sol üst, sağ alt, sol alt, sağ üst sıralaması
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # Sol üst (küçük toplam)
    rect[2] = pts[np.argmax(s)]      # Sağ alt (büyük toplam)

    # Sağ üst ve sol alt
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # Sağ üst
    rect[3] = pts[np.argmax(diff)]   # Sol alt

    # Hedef koordinatlar: 600x1200 dikdörtgen
    dst = np.array([[0, 0], [600, 0], [600, 1200], [0, 1200]], dtype="float32")
    
    # Perspektif dönüşüm matrisi hesapla ve uygula
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (600, 1200))



# ========================================
# BALON DOLULUK ORANI
# ========================================
# Belirtilen merkez noktasında bir dairenin (balon) içerisindeki siyah piksel oranını hesaplar
def bubble_fill_ratio(thresh, cx, cy, r=10):
    """
    Bir balonun (optik seçenek) ne kadar doldurulduğunu ölçer.
    
    Argümanlar:
        thresh: İkili (siyah/beyaz) görüntü
        cx: Balon merkez x koordinatı
        cy: Balon merkez y koordinatı
        r: Balon etrafındaki arama yarıçapı (pixel)
    
    Döndürür:
        0.0 ile 1.0 arasında doluluk oranı (1.0 = tamamen dolu)
    """
    h, w = thresh.shape
    
    # Arama bölgesinin sınırlarını belirle (görüntü sınırlarını aşmamak için)
    y1, y2 = max(0, cy-r), min(h, cy+r)
    x1, x2 = max(0, cx-r), min(w, cx+r)
    
    # Balon bölgesini çıkar
    bubble = thresh[y1:y2, x1:x2]
    
    if bubble.size == 0: return 0
    
    # Siyah piksel sayısını toplam piksel sayısına böl
    return cv2.countNonZero(bubble) / bubble.size




# ========================================
# ÖĞRENCİ NUMARASI OKU
# ========================================
# Formun sol üst kısmından 5 haneli öğrenci numarasını tespit eder
def read_student_no_fixed(thresh, debug_img):
    """
    Optik formdan öğrenci numarasını okur.
    5 sütun x 10 satır (0-9 rakamları) düzeni ile çalışır.
    
    Argümanlar:
        thresh: İkili (siyah/beyaz) form görüntüsü
        debug_img: Hata ayıklamak için test noktalarını çizeceğimiz kopyası
    
    Döndürür:
        5 haneli öğrenci numarası string olarak (örn: "12345")
    """
    # Öğrenci numarası balonlarının x koordinatları (5 sütun)
    xs = [45, 100, 155, 210, 265]
    
    # Öğrenci numarası balonlarının y koordinatları (10 satır: 0-9)
    ys = [140, 190, 240, 290, 340, 390, 445, 495, 550, 600]
    
    id_str = ""
    
    # Her sütun için işlem yap (her basamak)
    for col_idx, cx in enumerate(xs):
        fills = []
        
        # Bu sütundaki tüm balonları kontrol et (0-9 rakamları)
        for row_idx, cy in enumerate(ys):
            # Balonun doluluk oranını hesapla
            fills.append(bubble_fill_ratio(thresh, cx, cy, r=10))
            
            # Debug modu: balon merkez noktalarını mavi nokta ile işaretle
            if debug_img is not None:
                cv2.circle(debug_img, (cx, cy), 2, (255, 0, 0), -1)
        
        # En dolu balonu bul
        mx = max(fills)
        
        # Eğer doluluk oranı 0.15'den fazla ise balon seçilmiş demektir
        if mx > 0.15: 
            # En dolu balonun hangi satırda olduğunu bul (0-9 arasında)
            row_detected = fills.index(mx)
            digit = row_detected
            
            # Debug modu: seçilen balonu yeşil daire ile işaretle
            if debug_img is not None:
                cv2.circle(debug_img, (cx, ys[row_detected]), 12, (0, 255, 0), 2)
        else:
            # Hiçbir balon seçilmemiş, varsayılan olarak 0
            digit = 0
        
        # Bulunan rakamı string'e ekle
        id_str += str(digit)
    
    return id_str



# ========================================
# TEST CEVAPLARINI OKU
# ========================================
# Formun sağ kısmından 25 sorunun cevaplarını tespit eder (A, B, C, D, E)
def read_answers_fixed(thresh, debug_img):
    """
    Optik formdan test cevaplarını okur.
    25 soru x 5 şık (A, B, C, D, E) düzeni ile çalışır.
    
    Argümanlar:
        thresh: İkili (siyah/beyaz) form görüntüsü
        debug_img: Hata ayıklamak için test noktalarını çizeceğimiz kopyası
    
    Döndürür:
        Soru numarasından cevap şıkkına mapping {1: 'A', 2: 'B', ...}
    """
    # Test cevaplarının x koordinatları (5 şık: A, B, C, D, E)
    xs = [370, 417, 464, 511, 558]
    
    # Test cevaplarının y koordinatları (25 soru)
    ys = [
        78,  123, 168, 213, 258, 303, 348, 393, 438, 483,
        528, 573, 618, 663, 708, 753, 798, 843, 888, 933,
        978, 1023, 1068, 1113, 1158
    ]
    
    answers = {}
    
    # Her soru için işlem yap
    for q_idx, cy in enumerate(ys):
        fills = []
        
        # Bu sorunun tüm şıklarını kontrol et
        for c_idx, cx in enumerate(xs):
            # Şıkkın doluluk oranını hesapla
            fills.append(bubble_fill_ratio(thresh, cx, cy, r=10))
            
            # Debug modu: şık merkez noktalarını kırmızı nokta ile işaretle
            if debug_img is not None:
                cv2.circle(debug_img, (cx, cy), 2, (0, 0, 255), -1)
        
        # En dolu şıkkı bul
        mx = max(fills)
        
        # Doluluk oranlarını büyükten küçüğe sırala (en yüksek 2 değeri kontrol etmek için)
        sorted_fills = sorted(fills, reverse=True)
        
        # Eğer doluluk çok düşükse veya çok yakın iki şık varsa ("çift işaretleme") cevap boş
        if mx < 0.14 or (len(sorted_fills) > 1 and (sorted_fills[0] - sorted_fills[1] < 0.06)):
            ans = ""  # Boş / işaretlenmemiş
        else:
            # En dolu şıkkın indeksini bul
            idx = fills.index(mx)
            # İndeksi A, B, C, D, E'ye dönüştür
            ans = SIKLAR[idx]
            
            # Debug modu: seçilen şıkkı yeşil daire ile işaretle
            if debug_img is not None:
                cv2.circle(debug_img, (xs[idx], cy), 12, (0, 255, 0), 2)
        
        # Soru numarasından cevaba mapping (1-indexed)
        answers[q_idx + 1] = ans
    
    return answers



# ========================================
# OPTİK FORMU ANALİZ ET
# ========================================
# Verilen görüntü dosyasını okur, işler ve öğrenci numarası ile cevapları çıkarır
def optik_form_analiz_et(path, filename):
    """
    Optik form görüntüsünü tam olarak işler.
    
    Argümanlar:
        path: Görüntü dosyasının tam yolu
        filename: Görüntü dosyasının adı (debug dosyası için)
    
    Döndürür:
        (öğrenci_numarası, cevaplar_dictionary) tuple'ı
    """
    # Görüntüyü dosyadan oku
    img = cv2.imread(path)
    if img is None: 
        return "00000", {}

    # Formu hizala, kırp ve normalize et
    warped = formu_hizala_ve_kirp(img)
    
    # Renkli görüntüyü gri tona dönüştür
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    
    # Gürültü azaltmak için bulanıklık uygula
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # İkili görüntü oluştur (siyah/beyaz)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    # Debug görüntüsü: orijinal formun bir kopyası üzerine noktalar çizeceğiz
    debug_canvas = warped.copy()
    
    # Öğrenci numarasını oku
    ogr_no = read_student_no_fixed(thresh, debug_canvas)
    
    # Test cevaplarını oku
    answers = read_answers_fixed(thresh, debug_canvas)
    
    # Debug görüntüsünü dosyaya kaydet (hata ayıklama için)
    output_path = os.path.join(DEBUG_KLASORU, f"debug_{filename}")
    cv2.imwrite(output_path, debug_canvas)
    
    return ogr_no, answers



# ========================================
# ANA PROGRAM
# ========================================
# Optikler klasöründeki tüm formları okur, değerlendirir ve sonuçları Excel dosyasına kaydeder
def ana():
    """
    Ana program fonksiyonu:
    1. Optikler klasöründeki tüm görüntüleri bulur
    2. Her formu işler (öğrenci numarası ve cevapları çıkarır)
    3. Cevapları cevap anahtarı ile karşılaştırır
    4. Sonuçları Excel dosyasına kaydeder
    """
    # Optikler klasöründeki tüm görüntü dosyalarını bul
    # (jpg, jpeg, png formatlarını destekle)
    files = [f for f in os.listdir(OPTIKLER_KLASORU) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    # Sonuçları saklayacak liste
    results = []
    
    print("--- Optik Okuma Başladı ---")
    
    # Her optik form dosyası için işlem yap
    for f in files:
        # Dosyanın tam yolunu oluştur
        path = os.path.join(OPTIKLER_KLASORU, f)
        
        try:
            # Optik formu analiz et (öğrenci numarası ve cevapları al)
            ogr_no, cevaplar = optik_form_analiz_et(path, f)
            
            # Puanlama: doğru, yanlış ve boş cevapları say
            d, y, b = 0, 0, 0
            
            # 25 soru üzerinde döngü yap
            for q in range(1, 26):
                # Cevap anahtarından doğru cevapı al
                ans = CEVAP_ANAHTARI.get(q, "")
                
                # Öğrencinin bu soruya verdiği cevapı al
                ogr = cevaplar.get(q, "")
                
                if ogr == "": 
                    # Cevap boş
                    b += 1
                elif ogr == ans: 
                    # Cevap doğru
                    d += 1
                else: 
                    # Cevap yanlış
                    y += 1
            
            # Sonucu ekrana yazdır
            print(f" {f} -> No: {ogr_no} | Correct: {d} Wrong: {y} Empty: {b}")
            
            # Sonucu listeye ekle (Excel dosyasına yazılacak)
            results.append([f, ogr_no, d, y, b])
            
        except Exception as e:
            # Hata durumunda mesaj yazdır (form işlenemedi)
            print(f"Hata ({f}): {str(e)}")
    
    # Eğer en az bir form başarıyla işlendiyse sonuçları Excel dosyasına kaydet
    if results:
        # Pandas DataFrame oluştur
        df = pd.DataFrame(results, columns=["Dosya", "No", "Doğru", "Yanlış", "Boş"])
        
        # Excel dosyasına kaydet
        df.to_excel("optik_sonuclar.xlsx", index=False)
        print("\n Sonuçlar 'optik_sonuclar.xlsx' dosyasına kaydedildi")

# ========================================
# PROGRAM BAŞLANGICI
# ========================================
if __name__ == "__main__":
    ana()

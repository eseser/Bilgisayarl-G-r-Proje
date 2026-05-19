pkg load image;

% 1. Dosya Seçimi
[dosya, yol] = uigetfile({'*.jpg;*.png;*.jpeg', 'Resim Dosyalari'});
if isequal(dosya,0)
    error('Dosya secilmedi!');
end
img = imread([yol dosya]);
[h, w, ~] = size(img);

% 2. Köşe Seçimi ve Sınır Belirleme

% Gri seviyeye çevir ve siyah-beyaz maske oluştur
gri_orj = rgb2gray(img);
esik_orj = graythresh(gri_orj);
bw = im2bw(gri_orj, esik_orj);

% En büyük beyaz alanı bul ve küçük gürültüleri sil
bw_temiz = imopen(bw, strel("disk", 5, 0));
[etiketler, num] = bwlabel(bw_temiz);
ozellikler = regionprops(etiketler, 'Area', 'BoundingBox');

% En büyük alana sahip objeyi bul
[~, idx] = max([ozellikler.Area]);

% En büyük objenin sınırlarını al
maske = (etiketler == idx);
sinirlar = bwboundaries(maske);
sinir_noktalari = sinirlar{1};

% Sınır noktalarını X ve Y olarak ayır
y_ham = sinir_noktalari(:,1);
x_ham = sinir_noktalari(:,2);

% Matematiksel Köşe Sıralama
toplam = x_ham + y_ham;
fark = x_ham - y_ham;

[~, sol_ust_idx] = min(toplam);
[~, sag_alt_idx] = max(toplam);
[~, sag_ust_idx] = max(fark);
[~, sol_alt_idx] = min(fark);

kaynak_noktalar = [
    x_ham(sol_ust_idx), y_ham(sol_ust_idx);
    x_ham(sag_ust_idx), y_ham(sag_ust_idx);
    x_ham(sag_alt_idx), y_ham(sag_alt_idx);
    x_ham(sol_alt_idx), y_ham(sol_alt_idx)
];

% Tespit edilen noktaları görselleştir
figure(1); imshow(img); hold on;
plot(kaynak_noktalar(:,1), kaynak_noktalar(:,2), 'r*', 'MarkerSize', 15, 'LineWidth', 2);
line([kaynak_noktalar(:,1); kaynak_noktalar(1,1)], [kaynak_noktalar(:,2); kaynak_noktalar(1,2)], 'Color', 'g', 'LineWidth', 2);
title('Otomatik Tespit Edilen Koseler');
drawnow;

hedef_noktalar = [0, 0; 500, 0; 500, 700; 0, 700];

% 3. Perspektif Düzeltme
fprintf('Perspektif düzeltiliyor...\n');
T = maketform('projective', kaynak_noktalar, hedef_noktalar);
duzeltilmis = imtransform(img, T, 'XData', [0 500], 'YData', [0 700]);

% 4. Görüntü İyileştirme
gri = rgb2gray(duzeltilmis);
h_filtre = fspecial('average', [51 51]);
yerel_aydinlik = imfilter(gri, h_filtre, 'replicate');
final_bw = gri > (yerel_aydinlik * 0.92);

% 5. Sonuçları Göster
figure(2);
subplot(1,2,1); imshow(duzeltilmis); title('Perspektif Duzeltildi');
subplot(1,2,2); imshow(final_bw); title('Gölgelerden Arındırılmış Form');

fprintf('Islem Tamamlandi!\n');

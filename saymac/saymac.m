pkg load image

% 1. Görseli oku ve gri tonlamaya çevir
img = imread('C:\Users\akkur\Downloads\nohutlar.png');
gray_img = rgb2gray(img);

% 2. Siyah-Beyaz formata çevir
level = graythresh(gray_img);
binary_img = ~im2bw(gray_img, level);

% 3. İç boşlukları doldur ve 1000 pikselden küçük olan her şeyi haritadan sil
binary_img = imfill(binary_img, 'holes');
binary_img = bwareaopen(binary_img, 1000);

% 4. Nesneleri say
[labeled_img, num_objects] = bwlabel(binary_img);

% 5. Ekrana yazdır
fprintf('Görseldeki nesne sayısı: %d\n', num_objects);

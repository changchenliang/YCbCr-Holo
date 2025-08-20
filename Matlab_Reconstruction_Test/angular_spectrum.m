function [ du, img ] = angular_spectrum( dx, dy, r, obj, z )
%ANGULAR_SPECTRUM Summary of this function goes here
%   Detailed explanation goes here

du = dx;
[mm,nn] = size(abs(obj));

% dfx = 1/(dx*nn);
% dfy = 1/(dy*mm);
fx = linspace(-1/dx/2, 1/dx/2, nn);
fy = linspace(-1/dy/2, 1/dy/2, mm);
[fx, fy] = meshgrid(fx, fy);

% % Q operator with dfx, dfy at frequency plane
% pha = zeros(nn,mm);
% for ii = 1:nn
%     for jj = 1:mm
%         pha(ii,jj) = dfx^2*(ii-nn/2-0.5)^2 + dfy^2*(jj-mm/2-0.5)^2; % fx^2 + fy^2
%     end
% end

% pha = e_pha_dfx;
e_pha = exp(1i*2*pi*z/r.*sqrt(1-r^2.*(fx.^2+fy.^2)));

%shibu=real(e_pha);
%figure; imshow(abs(shibu));

tmp = fftshift(fft2(fftshift(obj)));
tmp = tmp.*e_pha;
img = fftshift(ifft2(fftshift(tmp)));
%img=img/(4*mm*nn);

return
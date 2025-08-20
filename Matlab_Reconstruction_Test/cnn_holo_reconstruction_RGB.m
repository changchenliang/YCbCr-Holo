clear; clc; 

lamdaR=6.38e-7; lamdaG=5.20e-7; lamdaB=4.50e-7;
dx=6.4e-6; dy=6.4e-6;
zmin=0.000;
zmax=0.012;
% d_range=zmax-zmin;                         % for intermediate
% zmin=zmin-d_range/2; zmax=zmax-d_range/2;  % for intermediate 

name='236';  %236 robots bmy 1 bunny cup kamakura make3D2 make3D3 nyu1 RedWeb1 simit lvroom
amp=double((imread(['..\example\' name '_amp_rgb_1.png'])))/255;
ampR = amp(:,:,1);
ampG = amp(:,:,2);
ampB = amp(:,:,3);
phi=double((imread(['..\example\' name '_phase_rgb_1.png'])))/255;
phiR = phi(:,:,1);
phiG = phi(:,:,2);
phiB = phi(:,:,3);
objR=ampR.*exp(1i.*(2*pi.*phiR-pi));
objG=ampG.*exp(1i.*(2*pi.*phiG-pi));
objB=ampB.*exp(1i.*(2*pi.*phiB-pi));

mkdir(['..\reconstruction_RGB\' name ]);
count=0;
imgcolor=zeros(size(objR,1),size(objR,2),3);
figure;
% pos = get(gcf, 'Position'); 
% pos(2) = 300;  
% set(gcf, 'Position', pos); 
for z1=zmin:(zmax-zmin)/50:zmax
    count=count+1;
    [ du, imgR ] = angular_spectrum( dx, dx, lamdaR, objR, z1 );
    [ du, imgG ] = angular_spectrum( dx, dx, lamdaG, objG, z1 );
    [ du, imgB ] = angular_spectrum( dx, dx, lamdaB, objB, z1 );
    imgcolor(:,:,1)=imgR;%imgR
    imgcolor(:,:,2)=imgG;%imgG
    imgcolor(:,:,3)=imgB;%imgB
    imshow(mat2gray(abs(imgcolor))); title(['z=' num2str(z1)], 'FontSize', 18, 'FontWeight', 'bold');
    imwrite((abs(imgcolor)), ['..\reconstruction_RGB\' name '\z=' num2str(count) '.jpg']);
    pause(0.1);
end


%CGH for SLM 
[mm, nn] = size(objR);
phiG_t=zeros(size(objR));
% theta=an*pi/180;
for ii=1:size(objR,1)
    for jj=1:size(objR,2)
%         phiG_t(ii,jj)=(jj)*dx*tan(theta)*2*pi/lamdaG;
        phiG_t(ii,jj)=(jj)*pi;
    end
end

% for offset=0:(1)/10:1
    obj_ampR = ampR;
    obj_ampG = ampG;
    obj_ampB = ampB;
    obj_phiR = angle(objR.*exp(1i.*phiG_t));
    obj_phiG = angle(objG.*exp(1i.*phiG_t));
    obj_phiB = angle(objB.*exp(1i.*phiG_t));
%     obj_phiR = angle(objR);                         
%     obj_phiG = angle(objG);
%     obj_phiB = angle(objB);
    M1=(checkerboard(1,size(objR,1)/2,size(objR,2)/2)>0.5);
    M2=~M1;
    p1_R = obj_phiR + acos(obj_ampR);
    p2_R = obj_phiR - acos(obj_ampR);
    phi_syn_R = M1 .* p1_R + M2 .* p2_R;

    p1_G = obj_phiG + acos(obj_ampG);
    p2_G = obj_phiG - acos(obj_ampG);
    phi_syn_G = M1 .* p1_G + M2 .* p2_G;

    p1_B = obj_phiB + acos(obj_ampB);
    p2_B = obj_phiB - acos(obj_ampB);
    phi_syn_B = M1 .* p1_B + M2 .* p2_B;

    phi_syn2_R = angle(exp(1i .* phi_syn_R));
    phi_syn2_G = angle(exp(1i .* phi_syn_G));
    phi_syn2_B = angle(exp(1i .* phi_syn_B));

    phi_syn2_R = (phi_syn2_R + pi) / (2 * pi);
    phi_syn2_G = (phi_syn2_G + pi) / (2 * pi);
    phi_syn2_B = (phi_syn2_B + pi) / (2 * pi);

    phi_syn2_R = enlarge_19201080(phi_syn2_R);
    phi_syn2_G = enlarge_19201080(phi_syn2_G);
    phi_syn2_B = enlarge_19201080(phi_syn2_B);

    phi_syn2 =zeros(size(phi_syn2_R,1),size(phi_syn2_R,2),3);
    phi_syn2(:,:,1)=phi_syn2_R;
    phi_syn2(:,:,2)=phi_syn2_G;
    phi_syn2(:,:,3)=phi_syn2_B;

    imwrite(phi_syn2, ['..\example\' name 'RGB_SLM_7681536.bmp']);





clear;
% clc;

addpath(genpath('Dataset/'));
dataDirectory = 'Dataset/';
resultDirectory = 'Results/';

dataName = { 'MSRC-v1'};
numberOfDatasets = length(dataName);

for objectDataset = 1 : 1
    
    options = [];
    options.WeightMode = 'HeatKernel';
    options.tt = 10;
    options.NormWeight = 'NCW';
    options.k = 5;
    options.KernelType = 'Gaussian';
    options.maxIter = 50;
    options.alpha = [10 10];
    layers = [100 50];
    
    odata = objectDataset;
    formatData = [dataDirectory, cell2mat(dataName(odata))];
    load(formatData);
    fprintf('Performing on dataset: %s\n', cell2mat(dataName(odata)));
    %normalize dataset
     data=X;
    numberOfView = numel(data);
    for i = 1 : numberOfView
%        [data{i}]=NormalizeData(data{i});
       data{1,i} = NormalizeFea(data{1,i}, 0);   
    end
    
clusNum = length(unique(gt));
 gamma = 1;
%  param1 = [0.001,0.01,0.1,1,10,100];
%  param2 = [0.001,0.01,0.1,1,10,100];
%  param3 = [0.001,0.01,0.1,1,10,100];
 param1 = [5];
 param2 = [1];
for i1 = param1
      lambda=i1;
  for i2=param2
    beta = i2;  
 fprintf('params:\t  lambda=%f \t beta=%f gamma=%f \n', lambda,beta,gamma);
 repnum=1;
for i=1:repnum
       t1=clock;
      [S_final,obj] =newalgo(data, options, layers, gt,lambda,beta,gamma);
     rand('twister',5489);
    C1 = SpectralClustering(S_final,clusNum);
    [A, N, PU,Ar] = ClusteringMeasure(gt,C1);
    [F,P,R] = compute_f(gt,C1);
    result = [A N PU Ar F P R];
      t2=clock;
        tempACC(i) = result(1);
        tempNMI(i) = result(2);
        tempPurity(i) = result(3);
        tempARI(i) = result(4);
        tempFscore(i) = result(5);
        tempPrecision(i) = result(6);
        tempRecall(i) = result(7);
        Time(i) = etime(t2,t1);
        
        ACC = [mean(tempACC),std(tempACC)];
        NMI = [mean(tempNMI),std(tempNMI)];
        Purity = [mean(tempPurity),std(tempPurity)];
        ARI = [mean(tempARI),std(tempARI)];
        Fscore = [mean(tempFscore),std(tempFscore)];
        Precision = [mean(tempPrecision),std(tempPrecision)];
        Recall = [mean(tempRecall),std(tempRecall)];
        Time = [mean(Time),std(Time)]; 
%     fprintf('ACC:%0.4f NMI:%0.4f PUR:%0.4f F:%0.4f P:%0.4f R:%0.4f time:%0.4f\n',result,time);

    
end
    ACC = roundn(ACC,-3)
    NMI = roundn(NMI,-3)
    Purity = roundn(Purity,-3)
    ARI = roundn(ARI,-3)
    Fscore =roundn(Fscore,-3)
    Precision =roundn(Precision,-3)
    Recall =roundn(Recall,-3)
    Time = roundn(Time,-3)

  end
end
end
function [S_final,obj] = newalgo(data, options, layers,gnd,lambda,beta,gamma)



maxIter = options.maxIter;
alpha = options.alpha;
clusNum = length(unique(gnd));
layerNum = numel(layers);
viewNum = numel(data);
n = size(data{1},2);
for i = 1:viewNum
    
    tempDim = size(data{i}, 2);
    Ker{i} = constructKernel(data{i}', data{i}', options); 
    TempWt = constructW(data{i}', options);
    if isfield(options, 'NormWeight') && strcmpi(options.NormWeight, 'NCW')
        D_mhalf = sum(TempWt, 2).^-.5;
        D_mhalf = spdiags(D_mhalf, 0, tempDim, tempDim);
        TempWt = D_mhalf * TempWt * D_mhalf;  
    end
    Wt{i} = TempWt;  
    DCol = full(sum(Wt{i}, 2));
    D{i} = spdiags(DCol, 0, speye(size(Wt{i}, 1)));
     
end

options1 = [];
options1.WeightMode = 'Binary';
options1.Metric = 'Euclidean';
options1.NeighborMode = 'KNN';
options1.k = 5; 
AT = cell(viewNum, 1); 
for view_idx = 1: viewNum
    A{view_idx} = constructA(data{view_idx}',options1);
    D1{view_idx} = diag(sum(A{view_idx}, 1));
    AT{view_idx} = D1{view_idx}\ A{view_idx};
end

bUpdateH = 1;
bUpdateLastH = 1;
verbose = 1;
bUpdateZ = 1; 
for i=1:viewNum
    S{i} = zeros(n);
    J{i} = zeros(n,n);
    Q{i} = zeros(n,n);
end
sX = [n, n, viewNum];  
pho = 0.1; 
mu = 1.3;


    W = cell(viewNum, layerNum);
    V = cell(viewNum, layerNum);
    % -------------------------------------------------------------------init W,V-------------------------------------------------------------
    for v_ind = 1:viewNum
        
        X = data{v_ind};
        for i_layer = 1:numel(layers)
            
            if i_layer == 1
                H = X;
            else
                H = V{v_ind, i_layer - 1}';
            end
            
            [W{v_ind, i_layer}, V{v_ind, i_layer}] = preSetCF(H, layers(i_layer), options);
        end
    end
    
       
    iter = 0;
while (iter < maxIter)
        
        iter = iter + 1;
        
        for v_ind = 1:viewNum

            V_tilde{v_ind, numel(layers)} = eye([size(data{v_ind}, 2), size(data{v_ind}, 2)]);
            for i_layer = numel(layers) - 1 : -1 : 1
                
                V_tilde{v_ind, i_layer} = W{v_ind, i_layer + 1} * V{v_ind, i_layer + 1}' * V_tilde{v_ind, i_layer + 1};
                
            end
            for i = 1 : numel(layers)
                if i == 1
                    
                    Phi = W{v_ind, i} * V{v_ind, i}';
                else
                    Phi = Phi * W{v_ind, i} * V{v_ind, i}';
                    
                end
             if bUpdateZ
                if i == 1
                    numerator = Ker{v_ind}* V_tilde{v_ind, i}' * V{v_ind, i};
                    denominator = Ker{v_ind} * W{v_ind, i} * V{v_ind, i}' * (V_tilde{v_ind, i} * V_tilde{v_ind, i}') * V{v_ind, i};
                    W{v_ind, i} = W{v_ind, i} .* (numerator ./ max(denominator, 1e-9));
                    
                    numerator = V_tilde{v_ind, i} * Ker{v_ind} * W{v_ind, i} + alpha(i) * Wt{v_ind} * V{v_ind, i};
                    denominator = ...
                        (V_tilde{v_ind, i} * V_tilde{v_ind, i}') * V{v_ind, i} * W{v_ind, i}' * Ker{v_ind} * W{v_ind, i} + alpha(i) * D{v_ind} * V{v_ind, i};
                    V{v_ind, i} = V{v_ind, i} .* (numerator ./ max(denominator, 1e-9));
                else
                    numerator = Phi' * Ker{v_ind} * V_tilde{v_ind, i}' * V{v_ind, i};
                    denominator = Phi' * Ker{v_ind} * Phi * W{v_ind, i} * V{v_ind, i}' * (V_tilde{v_ind, i} * V_tilde{v_ind, i}') * V{v_ind, i};
                    W{v_ind, i} = W{v_ind, i} .* (numerator ./ max(denominator, 1e-9));
                end

             end
                    
             if bUpdateH && (i < numel(layers) || (i == numel(layers) && bUpdateLastH))


                  
              if i == numel(layers)
                     
                    numerator = Ker{v_ind} *  Phi * W{v_ind, i}+lambda*S{v_ind}*V{v_ind,i}+lambda*S{v_ind}'*V{v_ind,i}+ alpha(i)  * Wt{v_ind} * V{v_ind, i}+(gamma/viewNum)*(AT{v_ind}')*V{v_ind, i};
                    denominator = V{v_ind, i} * W{v_ind, i}' * Phi' * Ker{v_ind} * Phi * W{v_ind, i}+lambda*S{v_ind} * S{v_ind}'*V{v_ind,i}+lambda*V{v_ind,i}+ alpha(i) * D{v_ind} * V{v_ind, i}+(gamma/(2*viewNum))*(AT{v_ind}'*AT{v_ind}*V{v_ind, i}+V{v_ind, i}); 
                    V{v_ind, i} = V{v_ind, i} .* (numerator ./ max(denominator, 1e-9));

                else
                    if i ~= 1
                        numerator = V_tilde{v_ind, i} * Ker{v_ind} * Phi * W{v_ind, i} + alpha(i) * Wt{v_ind} * V{v_ind, i};
                        denominator = (V_tilde{v_ind, i} * V_tilde{v_ind, i}') * V{v_ind, i} * W{v_ind, i}' * Phi' * Ker{v_ind} * Phi * W{v_ind, i} + alpha(i) * D{v_ind} * V{v_ind, i};
                        V{v_ind, i} = V{v_ind, i} .* (numerator ./ max(denominator, 1e-9));
                    end
              end               
            end
           end         
        end
 
%Update S
    for v = 1:viewNum
        B = J{v}-Q{v}/pho;
        S{v} = (lambda*V{v,numel(layers)}*V{v,numel(layers)}'+(pho/2)*eye(n))\(lambda*V{v,numel(layers)}*V{v,numel(layers)}'+(pho/2)*B);
    end
    
    %Update J
    S_tensor = cat(3, S{:,:});
    Q_tensor = cat(3, Q{:,:});
    s = S_tensor(:);
    q = Q_tensor(:);
    [j,~] = wshrinkObj(s+1/pho*q,beta/pho,sX,0,3);
    J_tensor = reshape(j, sX); 
    for v=1:viewNum
        J{v} = J_tensor(:,:,v);
    end

    %Update Q
    for v=1:viewNum
        Q{v} = Q{v} + pho*(S{v}-J{v});
    end
    
    %Update pho
    pho = pho*mu;

%     if verbose
%         disp(sprintf('#%d : %f', iter));
%     end

for iv=1:viewNum
  leq{iv}=S{iv}-J{iv};
end
leqm = cat(3,leq{:,:});
leqm2 = max(abs(leqm(:)));
err = max(leqm2);
obj(iter)=err;


    if verbose && length(gnd) > 1
        if mod(iter, 1) == 0|| iter ==1
            S_final = (1/viewNum)*S{1};
            for v = 2:viewNum
                S_final = S_final + (1/viewNum)*S{v};
            end
            
        end
    end

 end

   


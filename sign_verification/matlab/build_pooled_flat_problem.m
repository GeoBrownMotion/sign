function [flat_net, P] = build_pooled_flat_problem(net_info, X_nodes, edge_index)
%BUILD_POOLED_FLAT_PROBLEM  Pool-first MLP or SIGN as (P, flat MLP over z = P*vec(X)).
%   flat_net has no composed projection and no pooling layer, so the input set
%   can be mapped through P and reduced once, independent of graph size.

    num_nodes = size(X_nodes, 1);
    feature_dim = size(X_nodes, 2);

    if strcmp(net_info.model_family, 'sign')
        [~, info] = build_cora_sign_network_for_sample(net_info, X_nodes, edge_index);
        P = info.P;
    elseif strcmp(net_info.model_family, 'mlp_flat')
        P = eye(num_nodes * feature_dim);
    else
        P = full(kron(speye(feature_dim), ones(1, num_nodes) / num_nodes));
    end

    layers = {};
    for k = 1:numel(net_info.json_layers)
        L = net_info.json_layers(k);
        if ~strcmp(char(L.type), 'lin')
            continue;
        end
        layers{end + 1} = nnLinearLayer(double(L.W), double(L.b(:))); %#ok<AGROW>
        act = char(L.act);
        if strcmp(act, 'linear'); act = ''; end
        if ~isempty(act)
            layers{end + 1} = nnActivationLayer.instantiateFromString(act); %#ok<AGROW>
        end
    end
    flat_net = neuralNetwork(layers);
end

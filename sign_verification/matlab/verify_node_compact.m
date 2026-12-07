function T = verify_node_compact(cfg)
%VERIFY_NODE_COMPACT  Node-level MLP/SIGN verification without the hidden*Nd layer.
%   Uses the same sets as verify_node_batch, computed from one row of each operator:
%   target_node: first layer W1*(phi_i kron I_d), hidden*d, others folded into the bias.
%   all: first-layer output box W1*z + b1 +- eps*sum|W1*P_i|, then CORA from the
%   first activation (MLP inputs are the node's own d features in both scopes).
%   cfg: model_json, bundle_mat, run_name, model_name, dataset, eps_list, perturb_scope,
%   results_dir, cora_root, spec_margin, num_generators, falsifier_samples, max_samples.
%   If cfg.precomputed is true, bundle_mat is a per-model node_bundle.mat holding z0,
%   radius and witness displacements, because the operator rows do not fit in a file.

    setup_cora(cfg.cora_root);
    [~, net_info] = load_cora_network_from_json(cfg.model_json);
    B = load(cfg.bundle_mat);
    precomputed = isfield(cfg, 'precomputed') && cfg.precomputed;
    if precomputed
        d = size(B.x_nodes, 2);
    else
        X = double(B.x);
        [num_nodes, d] = size(X);
    end
    is_sign = strcmp(net_info.model_family, 'sign');
    if is_sign
        names = aux_operator_names(net_info.sign_config);
    else
        names = {'x0'};
    end
    L1 = net_info.json_layers(1);
    W1 = double(L1.W);
    b1 = double(L1.b(:));
    flat_net = aux_layers_to_net(net_info.json_layers, 1);
    tail_net = aux_layers_to_net(net_info.json_layers, 2, char(L1.act));

    options = struct;
    options.nn = struct('num_generators', cfg.num_generators, 'reuse_bounds', false);
    nodes = double(B.eval_nodes(:));
    nodes = nodes(1:min(cfg.max_samples, numel(nodes)));
    rows = {};
    for ni = 1:numel(nodes)
        node = nodes(ni);
        if precomputed
            target = double(B.y(ni));
            z0 = double(B.z0(ni, :))';
            phi_i = double(B.phi_diag(ni, :))';
            x_i = double(B.x_nodes(ni, :))';
            unit_radius = double(B.radius(ni, :))';
            dz = double(squeeze(B.dz(ni, :, :)));
            witness = @(eps_value, k) z0 + eps_value * dz(k, :)';
            num_all_witnesses = size(dz, 1);
        else
            Phi = aux_operator_rows(B, names, ni, node, num_nodes);   % K*N
            target = double(B.y(node));
            z0 = reshape((Phi * X)', [], 1);
            phi_i = Phi(:, node);
            x_i = X(node, :)';
            unit_radius = 0;
            for j = 1:d
                unit_radius = unit_radius + sum(abs(W1(:, (0:size(Phi, 1) - 1) * d + j) * Phi), 2);
            end
            witness = @(eps_value, k) z0 + reshape( ...
                (Phi * (eps_value * (2 * rand(num_nodes, d) - 1)))', [], 1);
            num_all_witnesses = cfg.falsifier_samples;
        end
        scores = double(flat_net.evaluate(z0, options));
        [~, idx] = max(scores);
        clean_correct = (idx - 1) == target;
        spec = build_cora_classification_spec(numel(scores), target, cfg.spec_margin);

        for eps_value = cfg.eps_list
            options.nn.feature_eps = eps_value;
            t0 = tic;
            if ~is_sign || strcmp(cfg.perturb_scope, 'target_node')
                C = W1 * kron(phi_i, speye(d));
                net = neuralNetwork([{nnLinearLayer(C, W1 * z0 + b1 - C * x_i)}, tail_net.layers']);
                S = compact(polyZonotope(x_i, eps_value * eye(d)));
            else
                c = W1 * z0 + b1;
                net = tail_net;
                if isfield(cfg, 'own_generators') && cfg.own_generators
                    % Keep the target's own d generators; only other nodes go into the box.
                    C = full(W1 * kron(phi_i, speye(d)));
                    rest = max(unit_radius - sum(abs(C), 2), 0);
                    S = polyZonotope(c, eps_value * [C, diag(rest)]);
                else
                    S = interval(c - eps_value * unit_radius, c + eps_value * unit_radius);
                end
            end
            net.reset();
            result = aux_prove(net, S, options, spec);
            result.runtime_sec = toc(t0);
            if ~strcmp(result.status, 'VERIFIED')
                own_only = ~is_sign || strcmp(cfg.perturb_scope, 'target_node');
                if own_only
                    candidates = @(k) z0 + kron(phi_i, eps_value * (2 * rand(d, 1) - 1));
                    num_witnesses = cfg.falsifier_samples;
                else
                    candidates = @(k) witness(eps_value, k);
                    num_witnesses = num_all_witnesses;
                end
                result = aux_falsify(result, flat_net, options, spec, scores, candidates, num_witnesses);
            end
            rows(end + 1, :) = {cfg.run_name, cfg.dataset, cfg.model_name, node - 1, eps_value, ...
                result.status, result.status_reason, clean_correct, ...
                strcmp(result.status, 'VERIFIED') && clean_correct, result.runtime_sec, ...
                result.margin_lb, cfg.perturb_scope}; %#ok<AGROW>
        end
    end
    T = cell2table(rows, 'VariableNames', {'run_name', 'dataset', 'model_name', 'sample_id', ...
        'eps', 'status', 'status_reason', 'clean_correct', 'certified_correct', 'runtime_sec', ...
        'margin_lb', 'perturb_scope'});
    if ~exist(cfg.results_dir, 'dir'); mkdir(cfg.results_dir); end
    writetable(T, fullfile(cfg.results_dir, [cfg.run_name, '.csv']));
end


function names = aux_operator_names(sc)
    names = [{'x0'}, compose('p%d', 1:sc.p), compose('s%d', 1:sc.s), compose('t%d', 1:sc.t)];
end


function Phi = aux_operator_rows(B, names, ni, node, num_nodes)
    Phi = zeros(numel(names), num_nodes);
    for k = 1:numel(names)
        if strcmp(names{k}, 'x0')
            Phi(k, node) = 1;
        else
            Phi(k, :) = B.(names{k})(ni, :);
        end
    end
end


function net = aux_layers_to_net(json_layers, first, first_act)
    layers = {};
    if nargin > 2 && ~isempty(first_act) && ~strcmp(first_act, 'linear')
        layers{end + 1} = nnActivationLayer.instantiateFromString(first_act);
    end
    for k = first:numel(json_layers)
        L = json_layers(k);
        layers{end + 1} = nnLinearLayer(double(L.W), double(L.b(:))); %#ok<AGROW>
        act = char(L.act);
        if ~isempty(act) && ~strcmp(act, 'linear')
            layers{end + 1} = nnActivationLayer.instantiateFromString(act); %#ok<AGROW>
        end
    end
    net = neuralNetwork(layers);
end


function r = aux_prove(net, S, options, spec)
    r = struct('status', 'UNKNOWN', 'status_reason', 'CORA could not prove spec.', ...
        'runtime_sec', NaN, 'margin_lb', NaN);
    try
        Y = net.evaluate(S, options);
        slack = interval(spec.A * Y).sup - spec.b;
        r.margin_lb = -max(slack);
        if all(slack <= 0)
            r.status = 'VERIFIED';
            r.status_reason = 'Spec verified.';
        end
    catch ME
        r.status = 'ERROR';
        r.status_reason = sprintf('%s: %s', ME.identifier, ME.message);
    end
end


function r = aux_falsify(r, flat_net, options, spec, scores, candidates, num_samples)
    if strcmp(r.status, 'ERROR'); return; end
    slack = spec.A * scores(:) - spec.b;
    if any(slack > 0)
        r.status = 'FALSIFIED';
        r.status_reason = 'Nominal violates spec.';
        r.margin_lb = -max(slack);
        return;
    end
    for k = 1:num_samples
        slack = spec.A * double(flat_net.evaluate(candidates(k), options)) - spec.b;
        if any(slack > 0)
            r.status = 'FALSIFIED';
            r.status_reason = 'Sampled witness violates spec.';
            r.margin_lb = -max(slack);
            return;
        end
    end
end

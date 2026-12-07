% Shared by run_gcn_edge_feasibility.m (local copy) and run_gcn_edge_by_size.m.
function r = edge_verify_one(model_json, smp, k, num_generators)
%EDGE_VERIFY_ONE  One sample at one k. Status VERIFIED / UNKNOWN / SKIP (misclassified or too
%   few removable edges) / ERROR (CORA failure, e.g. out of memory).
    r = struct('status', "ERROR", 'reason', "", 'runtime_sec', NaN, 'num_nodes', NaN, 'num_pert', NaN);
    try
        nn = neuralNetwork.readGNNetwork(model_json);
        X = double(unwrap(smp.row{1, 'input'}));
        ei = double(unwrap(smp.row{1, 'edge_index'}));
        target = double(unwrap(smp.row{1, 'target_label'}));
        target = target(1);
        [G, ~] = build_cora_graph_from_sample(size(X, 1), ei);
        if smp.node_level
            [nb, ~] = nearest(G, 1, nn.getNumMessagePassingSteps() + 1);
            sub = [1; nb];
            G = subgraph(G, sub);
            X = X(sub, :);
            nn = nn.reduceGNNForNode(1, G);
        end
        r.num_nodes = G.numnodes;
        x_vec = reshape(X, [], 1);
        options = struct;
        options.nn = struct('graph', G, 'num_generators', num_generators, 'reuse_bounds', false, ...
            'idx_pert_edges', [], 'invsqrt_order', 2);
        if ~smp.node_level
            % As in run_malnet_verification: without it CORA's tanh layers fail on these graphs.
            options.nn.add_approx_error_to_GI = true;
        end
        nn.reset();
        clean = double(nn.evaluate(x_vec, options));
        [~, ci] = max(clean(:));
        if ci - 1 ~= target
            r.status = "SKIP"; r.reason = "misclassified"; return;
        end
        rng(mod(double(smp.id), 2^31) * 10 + k);
        idx = aux_pert_edges(G, k);
        r.num_pert = numel(idx);
        if numel(idx) < k
            r.status = "SKIP"; r.reason = "too few removable edges"; return;
        end
        options.nn.idx_pert_edges = idx;
        nn.reset();
        t0 = tic;
        Y = nn.evaluate(polyZonotope(x_vec), options);
        r.runtime_sec = toc(t0);
        W = eye(numel(clean));
        W(:, ci) = W(:, ci) - 1;
        I = interval(W * Y);
        if all(I.sup <= 0)
            r.status = "VERIFIED";
        else
            r.status = "UNKNOWN";
        end
    catch ME
        r.status = "ERROR";
        r.reason = string(ME.identifier) + ": " + string(ME.message);
    end
end


function idx = aux_pert_edges(G, k)
    [~, n0] = max(degree(G));
    msp = G.minspantree('Root', n0, 'Type', 'forest').Edges.EndNodes;
    removable = G.rmedge(msp(:, 1), msp(:, 2));
    removable = removable.rmedge(1:G.numnodes, 1:G.numnodes);
    k = min(k, removable.numedges);
    if k == 0
        idx = [];
        return;
    end
    pick = removable.Edges.EndNodes(randsample(removable.numedges, k), :);
    idx = G.findedge(pick(:, 1), pick(:, 2));
end


function v = unwrap(v)
    if iscell(v)
        v = v{1};
    end
end

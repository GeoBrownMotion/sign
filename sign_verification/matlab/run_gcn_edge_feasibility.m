function T = run_gcn_edge_feasibility(dataset, time_limit_sec, num_workers, n_samples, num_generators, tag)
%RUN_GCN_EDGE_FEASIBILITY  GCN edge-perturbation verification (draft Table VIII) on the new datasets.
%   dataset: 'malnet' or 'products'. Follows run_enzymes_edge_perturbation.m: k in {1,3,5}
%   uncertain edges via CORA's idx_pert_edges, minimum spanning tree preserved, no feature
%   perturbation, argmax check on the output set. Misclassified samples are skipped, as in the
%   draft. Each (sample, k) runs on its own worker with time_limit_sec, so failures are measured.
%     malnet:   30 evenly spaced graphs of the 200 verification graphs (graph-level GCN).
%     products: the 10 eval nodes with the smallest 3-hop neighbourhoods (target is node 0).
%   Optional: n_samples (MalNet graphs, evenly spaced; default 30, 200 = all), num_generators
%   (CORA's generator budget, default 2000), tag (suffix of the output CSV). The random edge
%   choice is seeded by sample id and k, so a graph gets the same edges in every run.

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    setup_cora(fullfile(project, 'cora'));
    base = fullfile(project, 'sign_nnv_project', 'artifacts', dataset, 'gcn');
    results = fullfile(project, 'sign_nnv_project', 'results', dataset);
    model_json = fullfile(base, 'model_export.json');
    k_list = [1, 3, 5];
    if nargin < 4 || isempty(n_samples), n_samples = 30; end
    if nargin < 5 || isempty(num_generators), num_generators = 2000; end
    if nargin < 6, tag = ''; end

    samples = {};
    if strcmp(dataset, 'malnet')
        data = load_gnn_data_export(fullfile(base, 'data_export.json'));
        idx = unique(round(linspace(1, height(data), min(n_samples, height(data)))));
        for i = idx
            samples{end + 1} = struct('id', i - 1, 'row', data(i, :), 'node_level', false); %#ok<AGROW>
        end
    else
        nodes = jsondecode(fileread(fullfile(base, 'subgraphs', 'chosen.json')));
        for i = 1:numel(nodes)
            data = load_gnn_data_export(fullfile(base, 'subgraphs', sprintf('node_%d.json', nodes(i))));
            samples{end + 1} = struct('id', nodes(i), 'row', data(1, :), 'node_level', true); %#ok<AGROW>
        end
    end

    pool = gcp('nocreate');
    if isempty(pool) || pool.NumWorkers ~= num_workers
        delete(pool);
        pool = parpool('Processes', num_workers);
    end
    jobs = zeros(0, 2);
    futures = parallel.FevalFuture.empty(0, 1);
    for s = 1:numel(samples)
        for k = k_list
            futures(end + 1) = parfeval(pool, @edge_verify_one, 1, model_json, samples{s}, k, num_generators); %#ok<AGROW>
            jobs(end + 1, :) = [s, k]; %#ok<AGROW>
        end
    end

    timed_out = false(numel(futures), 1);
    % Stop once nothing is queued or running: a future can also end as 'failed', which the
    % previous finished/unavailable test never matched, so the loop waited forever.
    last = -1;
    while any(ismember({futures.State}, {'pending', 'queued', 'running'}))
        for i = find(strcmp({futures.State}, 'running'))
            if seconds(datetime('now', 'TimeZone', 'local') - futures(i).StartDateTime) > time_limit_sec
                cancel(futures(i));
                timed_out(i) = true;
            end
        end
        done = sum(~ismember({futures.State}, {'pending', 'queued', 'running'}));
        if done ~= last && (mod(done, 30) == 0 || done == numel(futures))
            fprintf('[edge %s%s] %d/%d runs done\n', dataset, tag, done, numel(futures));
            last = done;
        end
        pause(1);
    end
    states = {futures.State};
    fprintf('[edge %s%s] final states: %s\n', dataset, tag, strjoin(unique(states), ', '));

    rows = cell(numel(futures), 1);
    for i = 1:numel(futures)
        smp = samples{jobs(i, 1)};
        if timed_out(i)
            r = struct('status', "TIMEOUT", 'reason', sprintf("Exceeded %d s.", time_limit_sec), ...
                'runtime_sec', NaN, 'num_nodes', NaN, 'num_pert', NaN);
        elseif ~isempty(futures(i).Error)
            r = struct('status', "ERROR", 'reason', string(futures(i).Error.message), ...
                'runtime_sec', NaN, 'num_nodes', NaN, 'num_pert', NaN);
        else
            try
                r = fetchOutputs(futures(i));
            catch ME  % e.g. a worker that died (state failed/unavailable)
                r = struct('status', "ERROR", 'reason', "future " + string(futures(i).State) + ": " ...
                    + string(ME.message), 'runtime_sec', NaN, 'num_nodes', NaN, 'num_pert', NaN);
            end
        end
        rows{i} = table(string(dataset), smp.id, jobs(i, 2), r.status, string(r.reason), ...
            r.runtime_sec, r.num_nodes, r.num_pert, 'VariableNames', ...
            {'dataset', 'sample_id', 'k', 'status', 'status_reason', 'runtime_sec', 'num_nodes', 'num_pert'});
    end
    T = vertcat(rows{:});
    writetable(T, fullfile(results, sprintf('%s_gcn_edge%s.csv', dataset, tag)));
    disp(groupcounts(T, {'k', 'status'}));
end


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

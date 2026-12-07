function T = run_gcn_edge_by_size(dataset, time_limit_sec, n_samples, num_generators, tag, stop_after)
%RUN_GCN_EDGE_BY_SIZE  GCN edge-perturbation verification (draft Table X), smallest graphs first.
%   Same check as run_gcn_edge_feasibility.m (edge_verify_one: k in {1,3,5}, MST preserved, no
%   feature perturbation), but safe on graphs whose CORA run fills the machine's memory:
%     - one worker, one (sample, k) at a time, samples in increasing size;
%     - a run over time_limit_sec is cancelled; if the worker does not stop, the pool is deleted
%       and restarted, and the run is recorded as TIMEOUT;
%     - after stop_after consecutive samples where every k ended in ERROR or TIMEOUT, the larger
%       samples are not attempted and are recorded as NOT_RUN;
%     - the CSV is rewritten after every sample, so an interrupted run keeps its results.
%   dataset 'malnet': n_samples evenly spaced verification graphs (200 = all); 'products': the
%   10 smallest-neighbourhood eval nodes.

    if nargin < 6 || isempty(stop_after), stop_after = 5; end
    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    setup_cora(fullfile(project, 'cora'));
    base = fullfile(project, 'sign_nnv_project', 'artifacts', dataset, 'gcn');
    out_csv = fullfile(project, 'sign_nnv_project', 'results', dataset, sprintf('%s_gcn_edge%s.csv', dataset, tag));
    model_json = fullfile(base, 'model_export.json');
    k_list = [1, 3, 5];

    samples = {};
    if strcmp(dataset, 'malnet')
        data = load_gnn_data_export(fullfile(base, 'data_export.json'));
        for i = unique(round(linspace(1, height(data), min(n_samples, height(data)))))
            samples{end + 1} = struct('id', i - 1, 'row', data(i, :), 'node_level', false); %#ok<AGROW>
        end
    else
        nodes = jsondecode(fileread(fullfile(base, 'subgraphs', 'chosen.json')));
        for i = 1:numel(nodes)
            d = load_gnn_data_export(fullfile(base, 'subgraphs', sprintf('node_%d.json', nodes(i))));
            samples{end + 1} = struct('id', nodes(i), 'row', d(1, :), 'node_level', true); %#ok<AGROW>
        end
    end
    sizes = cellfun(@(s) size(unwrap_cell(s.row{1, 'input'}), 1), samples);
    [~, order] = sort(sizes);
    samples = samples(order);
    sizes = sizes(order);

    pool = fresh_pool();
    rows = {};
    streak = 0;
    for s = 1:numel(samples)
        smp = samples{s};
        if streak >= stop_after
            for k = k_list
                rows{end + 1} = row(dataset, smp.id, k, "NOT_RUN", sprintf( ...
                    "not attempted: %d smaller graphs in a row failed at every k", stop_after), ...
                    NaN, sizes(s), NaN); %#ok<AGROW>
            end
            continue;
        end
        failed = 0;
        for k = k_list
            f = parfeval(pool, @edge_verify_one, 1, model_json, smp, k, num_generators);
            t0 = tic;
            while ismember(f.State, {'pending', 'queued', 'running'}) && toc(t0) < time_limit_sec
                pause(0.5);
            end
            if ismember(f.State, {'pending', 'queued', 'running'})
                cancel(f);
                t1 = tic;
                while ismember(f.State, {'pending', 'queued', 'running'}) && toc(t1) < 15
                    pause(0.5);
                end
                if ismember(f.State, {'pending', 'queued', 'running'})
                    delete(pool);  % the worker is stuck (typically allocating); restart it
                    pool = fresh_pool();
                end
                r = struct('status', "TIMEOUT", 'reason', sprintf("Exceeded %d s.", time_limit_sec), ...
                    'runtime_sec', NaN, 'num_nodes', sizes(s), 'num_pert', NaN);
            else
                try
                    r = fetchOutputs(f);
                catch ME
                    r = struct('status', "ERROR", 'reason', string(ME.message), 'runtime_sec', NaN, ...
                        'num_nodes', sizes(s), 'num_pert', NaN);
                end
            end
            failed = failed + ismember(r.status, ["ERROR", "TIMEOUT"]);
            rows{end + 1} = row(dataset, smp.id, k, r.status, r.reason, r.runtime_sec, r.num_nodes, r.num_pert); %#ok<AGROW>
            if r.status == "SKIP" && r.reason == "misclassified"
                break;  % same answer for every k
            end
        end
        if r.status == "SKIP" && r.reason == "misclassified"
            for k = k_list(k_list > k)
                rows{end + 1} = row(dataset, smp.id, k, "SKIP", "misclassified", NaN, sizes(s), NaN); %#ok<AGROW>
            end
        else
            streak = (failed == numel(k_list)) * (streak + 1);
        end
        T = vertcat(rows{:});
        writetable(T, out_csv);
        fprintf('[edge %s%s] %d/%d graphs (n=%d): %s\n', dataset, tag, s, numel(samples), sizes(s), ...
            strjoin(T.status(end - numel(k_list) + 1:end)', ' '));
    end
    T = vertcat(rows{:});
    writetable(T, out_csv);
    delete(gcp('nocreate'));
    disp(groupcounts(T, {'k', 'status'}));
end


function pool = fresh_pool()
    delete(gcp('nocreate'));
    pool = parpool('Processes', 1);
end


function t = row(dataset, id, k, status, reason, rt, n, np)
    t = table(string(dataset), id, k, string(status), string(reason), rt, n, np, 'VariableNames', ...
        {'dataset', 'sample_id', 'k', 'status', 'status_reason', 'runtime_sec', 'num_nodes', 'num_pert'});
end


function v = unwrap_cell(v)
    if iscell(v)
        v = v{1};
    end
end

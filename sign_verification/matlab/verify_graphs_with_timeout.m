function T = verify_graphs_with_timeout(cfg, time_limit_sec, num_workers)
%VERIFY_GRAPHS_WITH_TIMEOUT  verify_cora_batch, one graph per parallel worker.
%   A graph still running after time_limit_sec is cancelled and recorded with
%   status TIMEOUT for each eps, so infeasibility is measured rather than hung on.

    data = load_gnn_data_export(cfg.data_json);
    pool = gcp('nocreate');
    if isempty(pool) || pool.NumWorkers ~= num_workers
        delete(pool);
        pool = parpool('Processes', num_workers);
    end

    n = min(cfg.max_samples, height(data));
    futures = parallel.FevalFuture.empty(0, 1);
    for i = 1:n
        c = cfg;
        c.data_table = data(i, :);
        c.max_samples = 1;
        c.run_name = sprintf('%s_s%d', cfg.run_name, i - 1);
        c.results_dir = fullfile(cfg.results_dir, 'per_sample', cfg.run_name);
        futures(i) = parfeval(pool, @verify_cora_batch, 1, c);
    end

    timed_out = false(n, 1);
    while true
        running = find(strcmp({futures.State}, 'running'));
        for i = running
            if seconds(datetime('now', 'TimeZone', 'local') - futures(i).StartDateTime) > time_limit_sec
                cancel(futures(i));
                timed_out(i) = true;
            end
        end
        if all(ismember({futures.State}, {'finished', 'unavailable'}))
            break;
        end
        pause(1);
    end

    tables = cell(n, 1);
    for i = 1:n
        if timed_out(i) || ~isempty(futures(i).Error)
            status = 'TIMEOUT';
            reason = sprintf('Exceeded %d s.', time_limit_sec);
            if ~timed_out(i)
                status = 'ERROR';
                reason = futures(i).Error.message;
            end
            tables{i} = table(repmat(string(cfg.run_name), numel(cfg.eps_list), 1), ...
                repmat(i - 1, numel(cfg.eps_list), 1), cfg.eps_list(:), ...
                repmat(string(status), numel(cfg.eps_list), 1), ...
                repmat(string(reason), numel(cfg.eps_list), 1), ...
                NaN(numel(cfg.eps_list), 1), NaN(numel(cfg.eps_list), 1), ...
                repmat(double(numel(data{i, 'input'}{1})), numel(cfg.eps_list), 1), ...
                'VariableNames', {'run_name', 'sample_id', 'eps', 'status', ...
                'status_reason', 'runtime_sec', 'margin_lb', 'input_dim'});
        else
            rows = fetchOutputs(futures(i));
            R = struct2table(rows, 'AsArray', true);
            tables{i} = table(string(R.run_name), repmat(i - 1, height(R), 1), R.eps, ...
                string(R.status), string(R.status_reason), R.runtime_sec, R.margin_lb, ...
                repmat(double(numel(data{i, 'input'}{1})), height(R), 1), ...
                'VariableNames', {'run_name', 'sample_id', 'eps', 'status', ...
                'status_reason', 'runtime_sec', 'margin_lb', 'input_dim'});
        end
    end

    T = vertcat(tables{:});
    if ~exist(cfg.results_dir, 'dir'); mkdir(cfg.results_dir); end
    writetable(T, fullfile(cfg.results_dir, [cfg.run_name, '.csv']));
end

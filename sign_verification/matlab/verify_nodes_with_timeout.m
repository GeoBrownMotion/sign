function T = verify_nodes_with_timeout(cfg, nodes, time_limit_sec, num_workers)
%VERIFY_NODES_WITH_TIMEOUT  verify_node_batch, one node per parallel worker.
%   nodes are 0-based. A node still running after time_limit_sec is cancelled and
%   recorded as TIMEOUT for each eps; a failed node is recorded as ERROR.

    pool = gcp('nocreate');
    if isempty(pool) || pool.NumWorkers ~= num_workers
        delete(pool);
        pool = parpool('Processes', num_workers);
    end

    n = numel(nodes);
    futures = parallel.FevalFuture.empty(0, 1);
    for i = 1:n
        c = cfg;
        c.node_indices = nodes(i);
        c.run_name = sprintf('%s_n%d', cfg.run_name, nodes(i));
        c.results_dir = fullfile(cfg.results_dir, 'per_sample', cfg.run_name);
        futures(i) = parfeval(pool, @verify_node_batch, 1, c);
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

    num_eps = numel(cfg.eps_list);
    tables = cell(n, 1);
    for i = 1:n
        if timed_out(i) || ~isempty(futures(i).Error)
            status = 'TIMEOUT';
            reason = sprintf('Exceeded %d s.', time_limit_sec);
            if ~timed_out(i)
                status = 'ERROR';
                reason = futures(i).Error.message;
            end
            tables{i} = table(repmat(string(cfg.run_name), num_eps, 1), ...
                repmat(nodes(i), num_eps, 1), cfg.eps_list(:), ...
                repmat(string(status), num_eps, 1), repmat(string(reason), num_eps, 1), ...
                NaN(num_eps, 1), NaN(num_eps, 1), NaN(num_eps, 1), ...
                'VariableNames', {'run_name', 'sample_id', 'eps', 'status', ...
                'status_reason', 'runtime_sec', 'margin_lb', 'num_nodes'});
        else
            rows = fetchOutputs(futures(i));
            R = struct2table(rows, 'AsArray', true);
            tables{i} = table(string(R.run_name), R.sample_id, R.eps, string(R.status), ...
                string(R.status_reason), R.runtime_sec, R.margin_lb, R.num_nodes, ...
                'VariableNames', {'run_name', 'sample_id', 'eps', 'status', ...
                'status_reason', 'runtime_sec', 'margin_lb', 'num_nodes'});
        end
    end

    T = vertcat(tables{:});
    if ~exist(cfg.results_dir, 'dir'); mkdir(cfg.results_dir); end
    writetable(T, fullfile(cfg.results_dir, [cfg.run_name, '.csv']));
end

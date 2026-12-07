function run_powergraph_verification(grid, models, max_samples, time_limit_sec, num_workers)
%RUN_POWERGRAPH_VERIFICATION  All-node feature verification for PowerGraph exports.
%   grid: 'ieee24' or 'ieee118'. models: directory names under artifacts/<grid>.
%   Graphs are small enough that the order-50 reduction removes no generators.

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    base = fullfile(project, 'sign_nnv_project', 'artifacts', grid);
    results = fullfile(project, 'sign_nnv_project', 'results', grid);

    for i = 1:numel(models)
        tag = models{i};
        cfg = default_sign_verification_config();
        cfg.cora_root = fullfile(project, 'cora');
        cfg.model_json = fullfile(base, tag, 'model_export.json');
        cfg.data_json = fullfile(base, tag, 'data_export.json');
        cfg.run_name = [grid, '_', tag];
        cfg.model_name = tag;
        cfg.dataset = grid;
        cfg.max_samples = max_samples;
        cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
        cfg.results_dir = results;
        cfg.pooled_flat_order = 50;
        cfg.add_approx_error_to_GI = true;

        t0 = tic;
        T = verify_graphs_with_timeout(cfg, time_limit_sec, num_workers);
        fprintf('%s %s wall=%.0fs\n', grid, tag, toc(t0));
        disp(groupcounts(T, {'eps', 'status'}));
    end
end

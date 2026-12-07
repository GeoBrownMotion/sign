function run_malnet_verification(models, max_samples, time_limit_sec, num_workers)
%RUN_MALNET_VERIFICATION  All-node feature verification for MalNet-Tiny exports.
%   models: cell array of model directory names under artifacts/malnet.
%   MLP/SIGN use the flat reduced problem (order 50); GCN runs CORA directly and
%   hits a (nodes*hidden)^2 dense allocation on larger graphs.

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    base = fullfile(project, 'sign_nnv_project', 'artifacts', 'malnet');
    results = fullfile(project, 'sign_nnv_project', 'results', 'malnet');

    for i = 1:numel(models)
        tag = models{i};
        cfg = default_sign_verification_config();
        cfg.cora_root = fullfile(project, 'cora');
        cfg.model_json = fullfile(base, tag, 'model_export.json');
        cfg.data_json = fullfile(base, tag, 'data_export.json');
        cfg.run_name = ['malnet_', tag];
        cfg.model_name = tag;
        cfg.dataset = 'MalNetTiny';
        cfg.max_samples = max_samples;
        cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
        cfg.results_dir = results;
        cfg.pooled_flat_order = 50;
        cfg.add_approx_error_to_GI = true;

        t0 = tic;
        T = verify_graphs_with_timeout(cfg, time_limit_sec, num_workers);
        fprintf('MALNET %s wall=%.0fs\n', tag, toc(t0));
        disp(groupcounts(T, {'eps', 'status'}));
    end
end

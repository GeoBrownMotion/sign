function run_mgtab_gcn_feasibility(num_nodes, time_limit_sec, num_workers)
%RUN_MGTAB_GCN_FEASIBILITY  Attempt CORA on the GCN for evenly spaced sampled nodes.

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    base = fullfile(project, 'sign_nnv_project', 'artifacts', 'mgtab');
    nodes = jsondecode(fileread(fullfile(base, 'eval_nodes.json')));
    nodes = nodes(round(linspace(1, numel(nodes), num_nodes)));
    scopes = {'target_node', 'all'};
    scope_tags = {'tn', 'all'};

    for s = 1:numel(scopes)
        cfg = default_sign_verification_config();
        cfg.cora_root = fullfile(project, 'cora');
        cfg.model_json = fullfile(base, 'gcn', 'model_export.json');
        cfg.data_json = fullfile(base, 'gcn', 'data_export.json');
        cfg.run_name = ['mgtab_', scope_tags{s}, '_gcn'];
        cfg.model_name = 'gcn';
        cfg.dataset = 'MGTAB_PCA32';
        cfg.max_samples = 1;
        cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
        cfg.num_generators = 5000;
        cfg.perturb_scope = scopes{s};
        cfg.results_dir = fullfile(project, 'sign_nnv_project', 'results', 'mgtab');
        T = verify_nodes_with_timeout(cfg, nodes, time_limit_sec, num_workers);
        disp(groupcounts(T, {'eps', 'status'}));
        disp(unique(T.status_reason));
    end
end

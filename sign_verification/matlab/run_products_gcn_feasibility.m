function run_products_gcn_feasibility(time_limit_sec)
%RUN_PRODUCTS_GCN_FEASIBILITY  Attempt CORA on the ogbn-products GCN, both threat models.
%   Each chosen eval node has its own data_export.json holding its 3-hop subgraph with
%   the target first (train_products_gcn.py picks the nodes with the smallest ones).

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    base = fullfile(project, 'sign_nnv_project', 'artifacts', 'products', 'gcn');
    results = fullfile(project, 'sign_nnv_project', 'results', 'products');
    nodes = jsondecode(fileread(fullfile(base, 'subgraphs', 'chosen.json')));
    scopes = {'target_node', 'all'};
    scope_tags = {'tn', 'all'};

    for s = 1:numel(scopes)
        tables = cell(numel(nodes), 1);
        for i = 1:numel(nodes)
            cfg = default_sign_verification_config();
            cfg.cora_root = fullfile(project, 'cora');
            cfg.model_json = fullfile(base, 'model_export.json');
            cfg.data_json = fullfile(base, 'subgraphs', sprintf('node_%d.json', nodes(i)));
            cfg.run_name = sprintf('products_%s_gcn_node%d', scope_tags{s}, nodes(i));
            cfg.model_name = 'gcn';
            cfg.dataset = 'ogbn-products';
            cfg.max_samples = 1;
            cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
            cfg.num_generators = 5000;
            cfg.perturb_scope = scopes{s};
            cfg.results_dir = fullfile(results, 'gcn_nodes');
            T = verify_nodes_with_timeout(cfg, 0, time_limit_sec, 1);
            T.sample_id(:) = nodes(i);
            tables{i} = T;
            fprintf('PRODUCTS GCN %s node %d: %s\n', scope_tags{s}, nodes(i), strjoin(T.status, ' '));
        end
        T = vertcat(tables{:});
        writetable(T, fullfile(results, sprintf('products_%s_gcn.csv', scope_tags{s})));
        disp(unique(T.status_reason));
    end
end

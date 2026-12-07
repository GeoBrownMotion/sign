function run_products_verification(models, max_samples, base, results)
%RUN_PRODUCTS_VERIFICATION  Compact MLP/SIGN verification for ogbn-products, both threat models.
%   models: cell array of model directory names; each holds model_export.json and
%   the node_bundle.mat written by train_products.py.

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    if nargin < 3
        base = fullfile(project, 'sign_nnv_project', 'artifacts', 'products');
        results = fullfile(project, 'sign_nnv_project', 'results', 'products');
    end
    scopes = {'target_node', 'all'};
    scope_tags = {'tn', 'allown'};

    for s = 1:numel(scopes)
        for i = 1:numel(models)
            tag = models{i};
            cfg = default_sign_verification_config();
            cfg.cora_root = fullfile(project, 'cora');
            cfg.model_json = fullfile(base, tag, 'model_export.json');
            cfg.bundle_mat = fullfile(base, tag, 'node_bundle.mat');
            cfg.precomputed = true;
            cfg.own_generators = true;
            cfg.run_name = ['products_', scope_tags{s}, '_', tag];
            cfg.model_name = tag;
            cfg.dataset = 'ogbn-products';
            cfg.max_samples = max_samples;
            cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
            cfg.num_generators = 5000;
            cfg.perturb_scope = scopes{s};
            cfg.results_dir = results;

            t0 = tic;
            T = verify_node_compact(cfg);
            fprintf('PRODUCTS %s %s wall=%.0fs\n', scope_tags{s}, tag, toc(t0));
            disp(groupcounts(T, {'eps', 'status'}));
        end
    end
end

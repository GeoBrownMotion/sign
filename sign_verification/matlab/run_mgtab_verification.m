function run_mgtab_verification(models, max_samples)
%RUN_MGTAB_VERIFICATION  Compact MLP/SIGN verification for MGTAB, both threat models.

    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    base = fullfile(project, 'sign_nnv_project', 'artifacts', 'mgtab');
    scopes = {'target_node', 'all'};
    scope_tags = {'tn', 'allown'};

    for s = 1:numel(scopes)
        for i = 1:numel(models)
            tag = models{i};
            cfg = default_sign_verification_config();
            cfg.cora_root = fullfile(project, 'cora');
            cfg.model_json = fullfile(base, tag, 'model_export.json');
            cfg.bundle_mat = fullfile(base, 'operator_rows.mat');
            cfg.own_generators = true;
            cfg.run_name = ['mgtab_', scope_tags{s}, '_', tag];
            cfg.model_name = tag;
            cfg.dataset = 'MGTAB_PCA32';
            cfg.max_samples = max_samples;
            cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
            cfg.num_generators = 5000;
            cfg.perturb_scope = scopes{s};
            cfg.results_dir = fullfile(project, 'sign_nnv_project', 'results', 'mgtab');

            t0 = tic;
            T = verify_node_compact(cfg);
            fprintf('MGTAB %s %s wall=%.0fs\n', scope_tags{s}, tag, toc(t0));
            disp(groupcounts(T, {'eps', 'status'}));
        end
    end
end

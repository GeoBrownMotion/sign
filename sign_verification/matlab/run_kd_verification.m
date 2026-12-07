function run_kd_verification(dataset, dirs, names, results_subdir)
%RUN_KD_VERIFICATION  CORA on tuned MLP-KD students, with the draft's per-dataset settings.
%   dataset is 'citeseer', 'ppi' or 'enzymes'. dirs{i} holds model_export.json and
%   data_export.json; names{i} goes into the run name. An MLP reads only its target node,
%   so target-node and all-node perturbation are the same problem and one run covers both.
%   results_subdir (default 'kd') is the folder under sign_nnv_project/results.

    if nargin < 4
        results_subdir = 'kd';
    end
    project = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..');
    for i = 1:numel(dirs)
        cfg = default_sign_verification_config();
        cfg.cora_root = fullfile(project, 'cora');
        cfg.model_json = fullfile(dirs{i}, 'model_export.json');
        cfg.data_json = fullfile(dirs{i}, 'data_export.json');
        cfg.run_name = ['kd_', dataset, '_', names{i}];
        cfg.model_name = names{i};
        cfg.eps_list = [0.001, 0.005, 0.01, 0.05];
        cfg.results_dir = fullfile(project, 'sign_nnv_project', 'results', results_subdir);
        switch dataset
            case 'citeseer'
                cfg.dataset = 'CiteSeer_PCA32';
                cfg.max_samples = 500;
                cfg.num_generators = 5000;
                cfg.perturb_scope = 'target_node';
                [~, ri] = verify_node_batch(cfg);
            case 'ppi'
                cfg.dataset = 'PPI';
                cfg.max_samples = 500;
                cfg.num_generators = 5000;
                cfg.task_level = 'multilabel';
                cfg.threshold = 0.0;
                [~, ri] = verify_node_batch(cfg);
            case 'enzymes'
                cfg.dataset = 'ENZYMES';
                cfg.max_samples = 120;
                [~, ri] = verify_sign_batch(cfg);
        end
        fprintf('KD %s %s: V=%d F=%d U=%d E=%d\n', dataset, names{i}, ri.status_counts.VERIFIED, ...
            ri.status_counts.FALSIFIED, ri.status_counts.UNKNOWN, ri.status_counts.ERROR);
    end
end

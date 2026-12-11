
import hydra
import pandas as pd
from pathlib import Path

from omegaconf import DictConfig


def group_scores_per_prompt(df, dset, min_scores):
    df_set = df[df['set']== dset]
    df_set['sample_id'] =  df_set['phrase_id_prompt'] + '_' + df_set['HL_severity'].astype(str)
    df_set_filter = df_set.groupby(['sample_id'])['scene_id'].agg(
        count= 'count',
    ).reset_index()

    samples_to_keep = df_set_filter[df_set_filter['count'] >= min_scores]['sample_id'].tolist()
    samples_remove = df_set_filter[df_set_filter['count'] < min_scores]['sample_id'].tolist()
    return df_set[df_set['sample_id'].isin(samples_to_keep)], df_set[~df_set['sample_id'].isin(samples_to_keep)]

@hydra.main(config_path="conf", config_name="keep_consistency", version_base=None)
def main(config: DictConfig):
    # Load the data
    df = pd.read_csv(config.data.input_file)
    df_discarded = pd.read_csv(config.data.discarded_file)
    datasets = []
    discarded = [df_discarded]
    for dset, min_samples in zip(['valid', 'eval', 'train'],
                    [config.filter.min_valid_scores,
                     config.filter.min_eval_scores,
                     config.filter.min_train_scores]):
        samples_keep, samples_remove = group_scores_per_prompt(df, dset, min_samples)
        datasets.append(samples_keep)
        discarded.append(samples_remove)

    datasets = pd.concat(datasets)
    outdata = Path(config.output.final_data)
    outdata.parent.mkdir(parents=True, exist_ok=True)

    datasets.to_csv(outdata, index=False)
    datasets.to_json(outdata.with_suffix('.json'), orient='records', indent=4)

    discarded = pd.concat(discarded)
    outdiscarded = Path(config.output.discarded_data)
    outdiscarded.parent.mkdir(parents=True, exist_ok=True)

    discarded.to_csv(outdiscarded, index=False)



if __name__ == "__main__":
    main()
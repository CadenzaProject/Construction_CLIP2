
import hydra
import pandas as pd
from pathlib import Path
from scipy.stats import binom

from omegaconf import DictConfig


def filter_xxx(df, cfg):
    # Filter severity
    df_severity = df[df[cfg.columns.hl_severity] == cfg.filter.severity]

    # Filter XXX (null responses)
    df_xxx = df_severity[df_severity[cfg.columns.response].isna()]

    # Count total responses per participant (count non-null — intended here)
    df_severity = df_severity.groupby(cfg.columns.participant_id).agg(
        response_severity=(cfg.columns.participant_id, 'count')
    )

    # Count XXX per participant — use size() since response is NaN
    df_xxx = df_xxx.groupby(cfg.columns.participant_id).agg(
        response_xxx=(cfg.columns.participant_id, 'count')
    )

    df_filtered = df_severity.join(df_xxx, how='left')
    df_filtered['response_xxx'] = df_filtered['response_xxx'].fillna(0).astype(int)

    return df_filtered.reset_index('participant_id')


def compute_binomial(df, cfg):
    df['empty_rate'] = df['response_xxx'] / df['response_severity']

    p = cfg.binomial.total_count_xxx / cfg.binomial.total_count

    df['p_value'] = df.apply(
        lambda row: 1.0 if row['response_xxx'] == 0
        else 1 - binom.cdf(row['response_xxx'] - 1, row['response_severity'], p),
        axis=1
    )

    df['flagged'] = (df['p_value'] < cfg.binomial.threshold).astype(int)

    return df.sort_values('flagged', ascending=False)


@hydra.main(config_path="conf", config_name="filter_xxx_participants", version_base=None)
def main(config: DictConfig):
    # Load the data
    df = pd.read_csv(config.data.input_file)
    print(f"Loaded {len(df)} rows from {config.data.input_file}")

    # Filter the data
    df_filtered = filter_xxx(df, config)
    df_filtered = compute_binomial(df_filtered, config)

    flagged_participants = df_filtered[df_filtered['flagged'] == 1][config.columns.participant_id]
    outfile = Path(config.output.discard_participants)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    flagged_participants.to_csv(outfile, index=False)

    df_filtered_discarded = df[~df[config.columns.participant_id].isin(flagged_participants.tolist())]
    outfile = Path(config.output.data_filtered)
    outfile.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving {len(df_filtered_discarded)} filtered data to {outfile}")
    df_filtered_discarded.to_csv(outfile, index=False)


    df_discarded = df[
        df[config.columns.participant_id].isin(flagged_participants.tolist())]
    outfile = Path(config.output.data_discarded)
    outfile.parent.mkdir(parents=True, exist_ok=True)


    print(f"Saving {len(df_discarded)} discarded data to {outfile}")
    df_discarded.to_csv(outfile, index=False)



if __name__ == "__main__":
    main()
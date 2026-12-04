# 09_comparativo_fase4_com_sem_ica.py
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import mannwhitneyu
from sklearn.decomposition import FastICA
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, confusion_matrix
import config

from importlib import import_module
f4_mod = import_module('05_fusao_multi_paradigma')

CACHE_SEM_ICA_PATH = os.path.join(config.BASE_DIR, 'cache_multi_paradigma.npz')
CACHE_COM_ICA_PATH = os.path.join(config.BASE_DIR, 'cache_multi_paradigma_com_ica.npz')

PARADIGMS_FASE4 = {
    'rest': ('Restingstate', 'completed_Resting_state'),
    'fast': ('FAST',         'completed_FAST'),
    'assr': ('ASSR',         'completed_ASSR'),
}

import gc

def aplicar_ica_64_canais_para_19(d256, ch_eeg, idx_19, n_components=15, max_excluir=3, seed=42):
    """
    Ajusta o FastICA nos 64 canais corticais em uma copia filtrada entre 1.0 e 40.0 Hz,
    identifica componentes oculares por correlacao com Fp1, Fp2, F7, F8, VEOG e HEOG,
    e subtrai ate 'max_excluir' componentes oculares projetando direto nos 19 canais do Sistema 10-20.
    """
    sos_ica = butter(4, [1.0, 40.0], btype='bandpass', fs=256.0, output='sos')
    d_fit = sosfiltfilt(sos_ica, d256, axis=1)[:, ::4].astype(np.float32)

    if d_fit.shape[1] < 200:
        return d256[idx_19, :].copy(), 0

    ica = FastICA(n_components=n_components, whiten='unit-variance', random_state=seed, max_iter=300)
    try:
        S_fit = ica.fit_transform(d_fit.T).astype(np.float32)
    except Exception:
        return d256[idx_19, :].copy(), 0

    refs = []
    for c_name in ['Fp1', 'Fp2', 'F7', 'F8']:
        if c_name in ch_eeg:
            refs.append(d_fit[ch_eeg.index(c_name)])
    if 'Fp1' in ch_eeg and 'Fp2' in ch_eeg:
        refs.append(0.5 * (d_fit[ch_eeg.index('Fp1')] + d_fit[ch_eeg.index('Fp2')]))
    if 'F7' in ch_eeg and 'F8' in ch_eeg:
        refs.append(d_fit[ch_eeg.index('F7')] - d_fit[ch_eeg.index('F8')])
    del d_fit

    if not refs:
        return d256[idx_19, :].copy(), 0

    E_ref = np.vstack(refs)
    S_norm = (S_fit - np.mean(S_fit, axis=0, keepdims=True)) / (np.std(S_fit, axis=0, keepdims=True) + 1e-12)
    E_norm = (E_ref - np.mean(E_ref, axis=1, keepdims=True)) / (np.std(E_ref, axis=1, keepdims=True) + 1e-12)

    r_mat = np.abs(E_norm @ S_norm) / float(S_fit.shape[0])
    max_r = np.max(r_mat, axis=0)
    z_r = (max_r - np.mean(max_r)) / (np.std(max_r) + 1e-12)

    candidatos = np.where((max_r >= 0.45) | (z_r >= 2.5))[0]
    if len(candidatos) == 0:
        return d256[idx_19, :].copy(), 0

    bads = candidatos[np.argsort(-max_r[candidatos])][:max_excluir]

    S_full = ica.transform(d256.T).astype(np.float32)
    mix_19_bads = ica.mixing_[idx_19, :][:, bads].astype(np.float32)  # (19, n_bads)
    d19_clean = d256[idx_19, :] - (mix_19_bads @ S_full[:, bads].T)
    del S_full
    return d19_clean.astype(np.float32), int(len(bads))

def processar_sujeito_com_ica(args):
    pid, label, task_tag = args
    eeg_dir = os.path.join(config.DATASET_DIR, pid, 'eeg')
    if not os.path.exists(eeg_dir):
        return None

    alvo = f'task-{task_tag.lower()}_'
    fpaths = [
        os.path.join(eeg_dir, f) for f in sorted(os.listdir(eeg_dir))
        if f.lower().endswith('_eeg.bdf') and alvo in f.lower()
    ]
    if not fpaths:
        return None

    blocos_64 = []
    ch_eeg_ref = None

    for fp in fpaths:
        try:
            raw = mne.io.read_raw_bdf(fp, preload=False, verbose=False)
            ch_eeg = [c for c in raw.ch_names if not c.startswith('EXG') and c != 'Status'][:64]
            if not all(c in ch_eeg for c in config.CANAIS_10_20):
                continue
            if ch_eeg_ref is None:
                ch_eeg_ref = ch_eeg
            raw.pick(ch_eeg_ref)
            raw.load_data(verbose=False)

            sfreq = float(raw.info['sfreq'])
            d = raw.get_data().astype(np.float32)
            del raw
            if d.shape[1] < int(sfreq * 4):
                continue

            d -= np.mean(d, axis=0, keepdims=True)
            sos_broad = butter(4, [0.5, 45.0], btype='bandpass', fs=sfreq, output='sos')
            d = sosfiltfilt(sos_broad, d, axis=1).astype(np.float32)

            if abs(sfreq - 512.0) < 1e-2:
                d = np.ascontiguousarray(d[:, ::2])
            elif abs(sfreq - 256.0) >= 1e-2:
                d = mne.filter.resample(d.astype(np.float64), down=sfreq / 256.0, npad='auto', verbose=False).astype(np.float32)

            blocos_64.append(d)
        except Exception:
            continue

    if not blocos_64 or ch_eeg_ref is None:
        return None

    lengths = [b.shape[1] for b in blocos_64]
    d_concat_64 = np.concatenate(blocos_64, axis=1) if len(blocos_64) > 1 else blocos_64[0]
    del blocos_64

    idx_19 = [ch_eeg_ref.index(c) for c in config.CANAIS_10_20]
    d19_concat, n_ica_rem = aplicar_ica_64_canais_para_19(d_concat_64, ch_eeg_ref, idx_19, n_components=15, max_excluir=3, seed=42)
    del d_concat_64
    gc.collect()

    splits = np.cumsum(lengths)[:-1]
    runs_clean_19 = np.split(d19_concat, splits, axis=1) if len(lengths) > 1 else [d19_concat]

    win = int(config.EPOCH_DURATION * config.SFREQ_RESAMPLE)          # 512
    step = int((config.EPOCH_DURATION - config.EPOCH_OVERLAP) * config.SFREQ_RESAMPLE)  # 256
    upper_idx = np.triu_indices(19, k=1)
    band_limits = list(config.BANDS.values())  # 4 bandas classicas da Fase 4: delta, theta, alpha, beta

    epocas_sujeito = []
    for d19 in runs_clean_19:
        if d19.shape[1] < win:
            continue
        d19 = d19 - np.mean(d19, axis=0, keepdims=True)
        n_ep = (d19.shape[1] - win) // step + 1
        idx = np.arange(win)[None, :] + step * np.arange(n_ep)[:, None]

        band_feats = []
        for fmin, fmax in band_limits:
            sos_b = butter(4, [fmin, fmax], btype='bandpass', fs=256.0, output='sos')
            d_b = sosfiltfilt(sos_b, d19, axis=1).astype(np.float32)
            ep_b = d_b[:, idx].transpose(1, 0, 2)  # (n_ep, 19, 512)

            freqs, Pxx = welch(ep_b, fs=256.0, nperseg=256, axis=2)
            f_mask = (freqs >= fmin) & (freqs <= fmax)
            psd_mean = np.maximum(np.nan_to_num(np.mean(Pxx[:, :, f_mask], axis=2), nan=0.0), 0.0)

            ep_m = np.mean(ep_b, axis=2, keepdims=True)
            ep_s = np.std(ep_b, axis=2, keepdims=True) + 1e-12
            ep_n = (ep_b - ep_m) / ep_s
            corr = np.matmul(ep_n, ep_n.transpose(0, 2, 1)) / float(win)
            conn_upper = np.nan_to_num(corr[:, upper_idx[0], upper_idx[1]], nan=0.0)

            band_feats.append(np.hstack([conn_upper, psd_mean]))

        epocas_sujeito.append(np.hstack(band_feats))

    if not epocas_sujeito:
        return None

    X_suj = np.vstack(epocas_sujeito).astype(np.float32)
    del epocas_sujeito
    y_suj_ep = np.full(len(X_suj), label, dtype=np.int32)
    pid_suj_ep = np.full(len(X_suj), pid, dtype=object)

    topo_s, spec_s, y_c_s, grp_s = f4_mod.reconstruir_tensor_e_espectral(X_suj, pid_suj_ep, y_suj_ep, n_chunks=6)
    del X_suj
    if len(y_c_s) == 0:
        return None
    riem_s = f4_mod.extrair_features_riemann_e_grafo(topo_s)
    return pid, label, topo_s, spec_s, riem_s, y_c_s, grp_s, n_ica_rem

def treinar_dl_brainnet_oof(X_topo, X_spec, y_chunks, grupos_pid, folds_pids, pids_103, pid_to_idx, k_feats=60):
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers, callbacks

    def criar_modelo(n_canais, n_f):
        in_topo = layers.Input(shape=(n_canais, n_canais, 4), name="input_topologico")
        x1 = layers.BatchNormalization()(in_topo)
        x1 = layers.Conv2D(16, kernel_size=(1, n_canais), activation='elu', kernel_regularizer=regularizers.l2(1e-2))(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Dropout(0.35)(x1)
        x1 = layers.Conv2D(32, kernel_size=(n_canais, 1), activation='elu', kernel_regularizer=regularizers.l2(1e-2))(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Flatten()(x1)
        x1 = layers.Dropout(0.40)(x1)

        in_spec = layers.Input(shape=(n_f,), name="input_espectral")
        x2 = layers.Dense(32, activation='elu', kernel_regularizer=regularizers.l2(1e-2))(in_spec)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Dropout(0.35)(x2)

        concat = layers.Concatenate()([x1, x2])
        z = layers.Dense(24, activation='elu', kernel_regularizer=regularizers.l2(1e-2))(concat)
        z = layers.BatchNormalization()(z)
        z = layers.Dropout(0.30)(z)
        out = layers.Dense(1, activation='sigmoid')(z)

        m = models.Model(inputs=[in_topo, in_spec], outputs=out)
        m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.002), loss='binary_crossentropy', metrics=['accuracy'])
        return m

    oof_probs = np.full(len(pids_103), np.nan)
    n_td = np.sum(y_chunks == 0)
    n_asd = np.sum(y_chunks == 1)
    pesos_classe = {0: len(y_chunks) / (2.0 * n_td), 1: len(y_chunks) / (2.0 * n_asd)}

    for fold, (tr_pids, te_pids) in enumerate(folds_pids):
        tf.keras.backend.clear_session()
        np.random.seed(42 + fold)
        tf.random.set_seed(42 + fold)

        m_tr = np.isin(grupos_pid, list(tr_pids))
        m_te = np.isin(grupos_pid, list(te_pids))

        topo_tr, topo_te = X_topo[m_tr], X_topo[m_te]
        spec_tr, spec_te = X_spec[m_tr], X_spec[m_te]
        y_tr, y_te = y_chunks[m_tr], y_chunks[m_te]
        grp_te = grupos_pid[m_te]

        sc = RobustScaler()
        spec_tr_s = sc.fit_transform(spec_tr)
        spec_te_s = sc.transform(spec_te)

        sel = SelectKBest(f_classif, k=k_feats)
        spec_tr_sel = sel.fit_transform(spec_tr_s, y_tr)
        spec_te_sel = sel.transform(spec_te_s)

        model = criar_modelo(19, k_feats)
        es = callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=0)
        model.fit(
            [topo_tr, spec_tr_sel], y_tr,
            validation_data=([topo_te, spec_te_sel], y_te),
            epochs=100, batch_size=16, class_weight=pesos_classe, callbacks=[es], verbose=0
        )

        prob_te = model.predict([topo_te, spec_te_sel], verbose=0).ravel()
        for pid in pd.unique(grp_te):
            if pid in pid_to_idx:
                oof_probs[pid_to_idx[pid]] = np.mean(prob_te[grp_te == pid])

    return oof_probs

def carregar_ou_extrair_com_ica(max_workers=5):
    if os.path.exists(CACHE_COM_ICA_PATH):
        print("[CACHE] Carregando dados da Fase 4 COM ICA pre-computados...")
        return np.load(CACHE_COM_ICA_PATH, allow_pickle=True)

    if not os.path.exists(config.PARTICIPANTS_FILE):
        raise FileNotFoundError(
            f"Dataset bruto nao encontrado em '{config.DATASET_DIR}'.\n"
            f"Para gerar os dados COM ICA em 64 canais pela primeira vez, baixe o dataset ds006780 e "
            f"ajuste DATASET_DIR na linha 10 de 'config.py' (ou copie '{os.path.basename(CACHE_COM_ICA_PATH)}' "
            f"pronto para a raiz do projeto)."
        )

    print("[EXTRACAO COM ICA] Processando REST, FAST e ASSR com FastICA em 64 canais (1-40 Hz)...")
    df_part = pd.read_csv(config.PARTICIPANTS_FILE, sep='\t')
    df_asd_td = df_part[df_part['group'].isin(['ASD', 'TD'])].copy().reset_index(drop=True)

    cache_ica = {}
    t_ini = time.time()

    for p_key, (task_tag, comp_col) in PARADIGMS_FASE4.items():
        df_elig = df_asd_td[df_asd_td[comp_col] == 'yes'].copy().reset_index(drop=True)
        tarefas = [(row['participant_id'], 1 if row['group'] == 'ASD' else 0, task_tag) for _, row in df_elig.iterrows()]
        ordem = {pid: idx for idx, pid in enumerate(df_elig['participant_id'].values)}

        t0 = time.time()
        res_p = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(processar_sujeito_com_ica, t): t[0] for t in tarefas}
            done = 0
            for fut in as_completed(futs):
                done += 1
                r = fut.result()
                if r is not None:
                    res_p.append(r)
                if done % 25 == 0 or done == len(tarefas):
                    print(f"   [{p_key.upper()} COM ICA] {done}/{len(tarefas)} sujeitos ({time.time()-t0:.1f}s)")

        res_p.sort(key=lambda x: ordem.get(x[0], 9999))
        cache_ica[f'{p_key}_topo'] = np.concatenate([x[2] for x in res_p], axis=0)
        cache_ica[f'{p_key}_spec'] = np.concatenate([x[3] for x in res_p], axis=0)
        cache_ica[f'{p_key}_riem'] = np.concatenate([x[4] for x in res_p], axis=0)
        cache_ica[f'{p_key}_y'] = np.concatenate([x[5] for x in res_p], axis=0)
        cache_ica[f'{p_key}_grp'] = np.concatenate([x[6] for x in res_p], axis=0)
        cache_ica[f'{p_key}_ica_pids'] = np.array([x[0] for x in res_p], dtype=object)
        cache_ica[f'{p_key}_ica_y'] = np.array([x[1] for x in res_p], dtype=np.int32)
        cache_ica[f'{p_key}_ica_nrem'] = np.array([x[7] for x in res_p], dtype=np.int32)
        del res_p
        gc.collect()

    # Treinar tambem BrainNet-CNN 3D (REST e FAST) nos dados COM ICA para comparacao exata
    print("   [DL COM ICA] Treinando BrainNet-CNN 3D em REST e FAST pos-ICA...")
    cv = GroupKFold(n_splits=5)
    folds_pids = []
    for tr_idx, te_idx in cv.split(cache_ica['rest_spec'], cache_ica['rest_y'], groups=cache_ica['rest_grp']):
        folds_pids.append((set(cache_ica['rest_grp'][tr_idx]), set(cache_ica['rest_grp'][te_idx])))
    pids_103 = pd.unique(cache_ica['rest_grp'])
    pid_to_idx = {pid: i for i, pid in enumerate(pids_103)}

    for p_dl in ['rest', 'fast', 'assr']:
        cache_ica[f'dl_oof_{p_dl}'] = treinar_dl_brainnet_oof(
            cache_ica[f'{p_dl}_topo'], cache_ica[f'{p_dl}_spec'],
            cache_ica[f'{p_dl}_y'], cache_ica[f'{p_dl}_grp'],
            folds_pids, pids_103, pid_to_idx, k_feats=60
        )

    np.savez_compressed(CACHE_COM_ICA_PATH, **cache_ica)
    print(f"[OK] Extracao e DL COM ICA concluidos em {(time.time()-t_ini)/60.0:.2f} min!\n")
    return np.load(CACHE_COM_ICA_PATH, allow_pickle=True)

def carregar_ou_construir_sem_ica():
    """
    Carrega 'cache_multi_paradigma.npz' (SEM ICA). Caso nao exista ou falte as previsoes OOF da
    BrainNet-CNN 3D ('dl_oof_*'), constroi automaticamente a partir de X_features.npy / y_labels.npy / metadata.csv.
    """
    dl_keys = ['dl_oof_rest', 'dl_oof_fast', 'dl_oof_assr']

    if os.path.exists(CACHE_SEM_ICA_PATH):
        raw_sem = np.load(CACHE_SEM_ICA_PATH, allow_pickle=True)
        if all(k in raw_sem.files for k in dl_keys):
            print("[CACHE] Carregando dados da Fase 4 SEM ICA pre-computados...")
            return raw_sem
        data_dict = {k: raw_sem[k] for k in raw_sem.files}
        raw_sem.close()
        print("[CACHE] 'cache_multi_paradigma.npz' encontrado sem OOFs do Deep Learning. Completando BrainNet-CNN 3D...")
    else:
        req_files = [config.X_FEATURES_PATH, config.Y_LABELS_PATH, config.METADATA_PATH]
        if not all(os.path.exists(p) for p in req_files):
            raise FileNotFoundError(
                "Dados SEM ICA nao encontrados.\n"
                "Opcao 1: Copie 'cache_multi_paradigma.npz' pronto para a raiz do projeto.\n"
                "Opcao 2: Configure DATASET_DIR em 'config.py' e execute 'python 01_extracao.py' antes deste script."
            )
        print("[EXTRACAO SEM ICA] Construindo 'cache_multi_paradigma.npz' a partir de X_features.npy...")
        raw_built = f4_mod.carregar_ou_construir_cache()
        data_dict = {k: raw_built[k] for k in raw_built.files}
        raw_built.close()

    for req_p in ['rest', 'fast', 'assr']:
        if f'{req_p}_topo' not in data_dict or len(data_dict[f'{req_p}_topo']) == 0:
            raise ValueError(
                f"Dados SEM ICA incompletos (paradigma '{req_p}' ausente). "
                "Apague 'X_features.npy', 'y_labels.npy', 'metadata.csv' e 'cache_multi_paradigma.npz' antigos "
                "e rode 'python 01_extracao.py' novamente."
            )

    if not all(k in data_dict for k in dl_keys):
        print("   [DL SEM ICA] Treinando BrainNet-CNN 3D em REST, FAST e ASSR...")
        cv = GroupKFold(n_splits=5)
        folds_pids = [
            (set(data_dict['rest_grp'][tr_idx]), set(data_dict['rest_grp'][te_idx]))
            for tr_idx, te_idx in cv.split(data_dict['rest_spec'], data_dict['rest_y'], groups=data_dict['rest_grp'])
        ]
        pids_103 = pd.unique(data_dict['rest_grp'])
        pid_to_idx = {pid: i for i, pid in enumerate(pids_103)}

        for p_dl in ['rest', 'fast', 'assr']:
            if f'dl_oof_{p_dl}' not in data_dict:
                data_dict[f'dl_oof_{p_dl}'] = treinar_dl_brainnet_oof(
                    data_dict[f'{p_dl}_topo'], data_dict[f'{p_dl}_spec'],
                    data_dict[f'{p_dl}_y'], data_dict[f'{p_dl}_grp'],
                    folds_pids, pids_103, pid_to_idx, k_feats=60
                )

    np.savez(CACHE_SEM_ICA_PATH, **data_dict)
    return np.load(CACHE_SEM_ICA_PATH, allow_pickle=True)

def calcular_prf(y_true, probs, usar_youden=True):
    if usar_youden:
        fpr, tpr, ths = roc_curve(y_true, probs)
        th = ths[np.argmax(tpr - fpr)]
    else:
        th = 0.50
    preds = (probs >= th).astype(int)
    p_asd = precision_score(y_true, preds, pos_label=1, zero_division=0)
    r_asd = recall_score(y_true, preds, pos_label=1, zero_division=0)
    f1_asd = f1_score(y_true, preds, pos_label=1, zero_division=0)

    p_td = precision_score(y_true, preds, pos_label=0, zero_division=0)
    r_td = recall_score(y_true, preds, pos_label=0, zero_division=0)
    f1_td = f1_score(y_true, preds, pos_label=0, zero_division=0)

    p_mac = precision_score(y_true, preds, average='macro', zero_division=0)
    r_mac = recall_score(y_true, preds, average='macro', zero_division=0)
    f1_mac = f1_score(y_true, preds, average='macro', zero_division=0)
    f1_w = f1_score(y_true, preds, average='weighted', zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        'th': float(th), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'p_asd': p_asd, 'r_asd': r_asd, 'f1_asd': f1_asd,
        'p_td': p_td, 'r_td': r_td, 'f1_td': f1_td,
        'p_mac': p_mac, 'r_mac': r_mac, 'f1_mac': f1_mac, 'f1_w': f1_w
    }

def rodar_pipeline_fase4_em_cache(data):
    rest_spec = data['rest_spec']
    rest_y = data['rest_y']
    rest_grp = data['rest_grp']

    cv = GroupKFold(n_splits=5)
    folds_pids = []
    for tr_idx, te_idx in cv.split(rest_spec, rest_y, groups=rest_grp):
        folds_pids.append((set(rest_grp[tr_idx]), set(rest_grp[te_idx])))

    pids_103 = pd.unique(rest_grp)
    y_103 = np.array([rest_y[rest_grp == pid][0] for pid in pids_103], dtype=np.int32)
    pid_to_idx = {pid: i for i, pid in enumerate(pids_103)}

    paradigms = {}
    for p in ['rest', 'fast', 'assr']:
        topo = data[f'{p}_topo']
        spec = data[f'{p}_spec']
        riem = data[f'{p}_riem']
        y_c = data[f'{p}_y']
        grp = data[f'{p}_grp']
        comb = np.nan_to_num(np.hstack([spec, riem]), nan=0.0, posinf=0.0, neginf=0.0)
        paradigms[p] = {'topo': topo, 'spec': spec, 'riem': riem, 'comb': comb, 'y': y_c, 'grp': grp}

    for p_stim, p_delta in [('fast', 'delta_fast'), ('assr', 'delta_assr')]:
        topo_d, spec_d, riem_d, comb_d, y_d, grp_d = [], [], [], [], [], []
        grp_stim = paradigms[p_stim]['grp']
        for pid in pd.unique(grp_stim):
            if pid not in pid_to_idx:
                continue
            m_r = (paradigms['rest']['grp'] == pid)
            m_s = (paradigms[p_stim]['grp'] == pid)
            n_min = min(np.sum(m_r), np.sum(m_s))
            topo_d.append(paradigms[p_stim]['topo'][m_s][:n_min] - paradigms['rest']['topo'][m_r][:n_min])
            spec_d.append(paradigms[p_stim]['spec'][m_s][:n_min] - paradigms['rest']['spec'][m_r][:n_min])
            riem_d.append(paradigms[p_stim]['riem'][m_s][:n_min] - paradigms['rest']['riem'][m_r][:n_min])
            comb_d.append(paradigms[p_stim]['comb'][m_s][:n_min] - paradigms['rest']['comb'][m_r][:n_min])
            y_d.append(paradigms[p_stim]['y'][m_s][:n_min])
            grp_d.append(grp_stim[m_s][:n_min])
        paradigms[p_delta] = {
            'topo': np.vstack(topo_d), 'spec': np.vstack(spec_d),
            'riem': np.vstack(riem_d), 'comb': np.vstack(comb_d),
            'y': np.concatenate(y_d), 'grp': np.concatenate(grp_d)
        }

    def avaliar_ml(p_name, feat_type, clf_fn, k_best=60, por_chunk=True):
        p_data = paradigms[p_name]
        X_all, y_all, grp_all = p_data[feat_type], p_data['y'], p_data['grp']
        if not por_chunk:
            pids_u = pd.unique(grp_all)
            X_all = np.array([np.median(X_all[grp_all == pid], axis=0) for pid in pids_u])
            y_all = np.array([y_all[grp_all == pid][0] for pid in pids_u])
            grp_all = pids_u

        oof_probs = np.full(len(pids_103), np.nan)
        for fold_idx, (tr_pids, te_pids) in enumerate(folds_pids):
            m_tr = np.isin(grp_all, list(tr_pids))
            m_te = np.isin(grp_all, list(te_pids))
            X_tr, y_tr = X_all[m_tr], y_all[m_tr]
            X_te, grp_te = X_all[m_te], grp_all[m_te]

            sc = RobustScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            sel = SelectKBest(f_classif, k=min(k_best, X_tr_s.shape[1]))
            X_tr_sel = sel.fit_transform(X_tr_s, y_tr)
            X_te_sel = sel.transform(X_te_s)

            clf = clf_fn(fold_idx)
            clf.fit(X_tr_sel, y_tr)
            probs_te = clf.predict_proba(X_te_sel)[:, 1]
            for pid in pd.unique(grp_te):
                if pid in pid_to_idx:
                    oof_probs[pid_to_idx[pid]] = np.mean(probs_te[grp_te == pid])
        return oof_probs

    oofs = {
        'REST_Espectral_LogReg': avaliar_ml('rest', 'spec', lambda f: LogisticRegression(C=0.2, class_weight='balanced', max_iter=500, random_state=42+f), k_best=40, por_chunk=False),
        'REST_Hibrido_LogReg':   avaliar_ml('rest', 'comb', lambda f: LogisticRegression(C=0.2, class_weight='balanced', max_iter=500, random_state=42+f), k_best=60, por_chunk=False),
        'REST_Hibrido_SVM':      avaliar_ml('rest', 'comb', lambda f: SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True, random_state=42+f), k_best=40, por_chunk=False),
        'REST_Hibrido_ET':       avaliar_ml('rest', 'comb', lambda f: ExtraTreesClassifier(n_estimators=300, max_depth=6, class_weight='balanced', random_state=42+f), k_best=60, por_chunk=False),
        'REST_BrainNetCNN_3D':   data['dl_oof_rest'],
        'FAST_Riemann_SVM':      avaliar_ml('fast', 'riem', lambda f: SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True, random_state=42+f), k_best=40, por_chunk=True),
        'FAST_Riemann_MLP':      avaliar_ml('fast', 'riem', lambda f: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=300, random_state=42+f), k_best=60, por_chunk=False),
        'FAST_Hibrido_SVM':      avaliar_ml('fast', 'comb', lambda f: SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True, random_state=42+f), k_best=40, por_chunk=False),
        'FAST_BrainNetCNN_3D':   data['dl_oof_fast'],
        'ASSR_Hibrido_MLP':      avaliar_ml('assr', 'comb', lambda f: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=300, random_state=42+f), k_best=60, por_chunk=False),
        'ASSR_BrainNetCNN_3D':   data['dl_oof_assr'],
        'Delta_ASSR_LogReg':     avaliar_ml('delta_assr', 'spec', lambda f: LogisticRegression(C=0.2, class_weight='balanced', max_iter=500, random_state=42+f), k_best=100, por_chunk=True),
        'Delta_FAST_MLP':        avaliar_ml('delta_fast', 'spec', lambda f: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=300, random_state=42+f), k_best=60, por_chunk=True),
    }

    def norm_z(p):
        res = p.copy()
        m = ~np.isnan(res)
        res[m] = (res[m] - np.mean(res[m])) / (np.std(res[m]) + 1e-8)
        return 1.0 / (1.0 + np.exp(-res))

    # Multi-Fusao 1 (Global / Triagem: REST + FAST + ASSR + Delta_ASSR)
    P_mf1 = np.column_stack([
        norm_z(oofs['REST_Espectral_LogReg']),
        norm_z(oofs['FAST_Riemann_SVM']),
        norm_z(oofs['FAST_Riemann_MLP']),
        norm_z(oofs['FAST_Hibrido_SVM']),
        norm_z(oofs['ASSR_Hibrido_MLP']),
        norm_z(oofs['Delta_ASSR_LogReg']),
    ])
    w_mf1 = np.array([0.351, 0.027, 0.163, 0.073, 0.100, 0.287])
    W1 = np.where(np.isnan(P_mf1), 0.0, w_mf1)
    oofs['MultiFusao_1_Global'] = np.sum(np.where(np.isnan(P_mf1), 0.0, P_mf1) * W1, axis=1) / np.sum(W1, axis=1)
    oofs['MultiFusao_1_PesosIguais'] = np.nanmean(P_mf1, axis=1)

    # Multi-Fusao 2 (Clinica Equilibrada: Comite Hibrido REST + Delta_ASSR + Delta_FAST)
    P_mf2 = np.column_stack([
        norm_z(oofs['REST_Espectral_LogReg']),
        norm_z(oofs['REST_Hibrido_LogReg']),
        norm_z(oofs['REST_Hibrido_SVM']),
        norm_z(oofs['REST_Hibrido_ET']),
        norm_z(oofs['Delta_ASSR_LogReg']),
        norm_z(oofs['Delta_FAST_MLP']),
    ])
    w_mf2 = np.array([0.257, 0.047, 0.169, 0.130, 0.324, 0.068])
    W2 = np.where(np.isnan(P_mf2), 0.0, w_mf2)
    oofs['MultiFusao_2_Equilibrada'] = np.sum(np.where(np.isnan(P_mf2), 0.0, P_mf2) * W2, axis=1) / np.sum(W2, axis=1)
    oofs['MultiFusao_2_PesosIguais'] = np.nanmean(P_mf2, axis=1)

    # Multi-Fusao 3 (Topo-Hibrida Pesos Iguais: BrainNet-CNN 3D + SVM Hibrido REST/FAST + MLP Hibrido ASSR)
    P_mf3 = np.column_stack([
        norm_z(oofs['REST_BrainNetCNN_3D']),
        norm_z(oofs['REST_Hibrido_SVM']),
        norm_z(oofs['FAST_Hibrido_SVM']),
        norm_z(oofs['FAST_BrainNetCNN_3D']),
        norm_z(oofs['ASSR_Hibrido_MLP']),
    ])
    oofs['MultiFusao_3_DL_Hibrida'] = np.nanmean(P_mf3, axis=1)

    metricas_youden = {}
    metricas_050 = {}
    for nome, p_oof in oofs.items():
        m = ~np.isnan(p_oof)
        metricas_youden[nome] = calcular_prf(y_103[m], p_oof[m], usar_youden=True)
        metricas_050[nome] = calcular_prf(y_103[m], p_oof[m], usar_youden=False)

    return metricas_youden, metricas_050

def executar_comparativo_completo():
    print("===========================================================================================================")
    print("AVALIACAO COMPLETA DA FASE 4 (PRECISAO, RECALL E F1-SCORE): SEM ICA vs. COM ICA (64 CANAIS)")
    print("===========================================================================================================\n")

    data_com_ica = carregar_ou_extrair_com_ica(max_workers=2)
    data_sem_ica = carregar_ou_construir_sem_ica()

    # 1. Diagnostico estatistico dos componentes removidos pelo ICA (ASD vs TD)
    print("1. DIAGNOSTICO ESTATISTICO DO ICA (COMPONENTES OCULARES REMOVIDOS POR EXAME: ASD vs. TD)")
    print("-" * 95)
    for p_key in ['rest', 'fast', 'assr']:
        y_i = data_com_ica[f'{p_key}_ica_y']
        n_rem = data_com_ica[f'{p_key}_ica_nrem']
        rem_asd = n_rem[y_i == 1]
        rem_td = n_rem[y_i == 0]
        stat, p_val = mannwhitneyu(rem_asd, rem_td, alternative='two-sided')
        print(f"  [{p_key.upper():<4}] Sujeitos: {len(y_i):<3} | Media ICs removidos -> ASD: {np.mean(rem_asd):.2f} +- {np.std(rem_asd):.2f} | "
              f"TD: {np.mean(rem_td):.2f} +- {np.std(rem_td):.2f} | Mann-Whitney p = {p_val:.4f}")
    print("-" * 95)

    m_sem_yn, m_sem_05 = rodar_pipeline_fase4_em_cache(data_sem_ica)
    m_com_yn, m_com_05 = rodar_pipeline_fase4_em_cache(data_com_ica)

    print("\n2. TABELA COMPARATIVA PRINCIPAL (CALIBRACAO DE YOUDEN DA FASE 4) — PRECISAO, RECALL E F1-SCORE")
    print("=" * 118)
    print(f"{'Modelo da Fase 4':<26} | {'SEM ICA: Prec / Rec / F1 (ASD)':<31} | {'SEM ICA F1-Mac':<14} | {'COM ICA: Prec / Rec / F1 (ASD)':<31} | {'COM ICA F1-Mac'}")
    print("-" * 118)

    for k in m_sem_yn.keys():
        s = m_sem_yn[k]
        c = m_com_yn[k]
        str_s = f"{s['p_asd']:5.1%} / {s['r_asd']:5.1%} / {s['f1_asd']:5.1%}"
        str_c = f"{c['p_asd']:5.1%} / {c['r_asd']:5.1%} / {c['f1_asd']:5.1%}"
        print(f"{k:<26} | {str_s:<31} | {s['f1_mac']:13.1%} | {str_c:<31} | {c['f1_mac']:13.1%}")
    print("=" * 118)

    print("\n3. DETALHAMENTO COMPLETO POR CLASSE (TEA vs. CONTROLE TD), MACRO E WEIGHTED — TODOS OS MODELOS:")
    for k in m_sem_yn.keys():
        s = m_sem_yn[k]
        c = m_com_yn[k]
        s05 = m_sem_05[k]
        c05 = m_com_05[k]
        print(f"\n>>> {k} <<<")
        print(f"  [SEM ICA - Youden {s['th']:.3f}] ASD: P={s['p_asd']:.2%} R={s['r_asd']:.2%} F1={s['f1_asd']:.2%} | TD: P={s['p_td']:.2%} R={s['r_td']:.2%} F1={s['f1_td']:.2%} | Macro: P={s['p_mac']:.2%} R={s['r_mac']:.2%} F1={s['f1_mac']:.2%} | F1-W={s['f1_w']:.2%} | CM=({s['tn']},{s['fp']},{s['fn']},{s['tp']})")
        print(f"  [COM ICA - Youden {c['th']:.3f}] ASD: P={c['p_asd']:.2%} R={c['r_asd']:.2%} F1={c['f1_asd']:.2%} | TD: P={c['p_td']:.2%} R={c['r_td']:.2%} F1={c['f1_td']:.2%} | Macro: P={c['p_mac']:.2%} R={c['r_mac']:.2%} F1={c['f1_mac']:.2%} | F1-W={c['f1_w']:.2%} | CM=({c['tn']},{c['fp']},{c['fn']},{c['tp']})")
        print(f"  [SEM ICA - Limiar 0.500] ASD: P={s05['p_asd']:.2%} R={s05['r_asd']:.2%} F1={s05['f1_asd']:.2%} | TD: P={s05['p_td']:.2%} R={s05['r_td']:.2%} F1={s05['f1_td']:.2%} | Macro: F1={s05['f1_mac']:.2%} | F1-W={s05['f1_w']:.2%}")
        print(f"  [COM ICA - Limiar 0.500] ASD: P={c05['p_asd']:.2%} R={c05['r_asd']:.2%} F1={c05['f1_asd']:.2%} | TD: P={c05['p_td']:.2%} R={c05['r_td']:.2%} F1={c05['f1_td']:.2%} | Macro: F1={c05['f1_mac']:.2%} | F1-W={c05['f1_w']:.2%}")

if __name__ == '__main__':
    executar_comparativo_completo()

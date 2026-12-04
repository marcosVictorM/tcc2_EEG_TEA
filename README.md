# Diagnóstico Computacional do TEA via Eletroencefalografia (EEG) — Fase 4 (Sem ICA vs. Com ICA)

**Contexto:** Trabalho de Conclusão de Curso (TCC) — Engenharia da Computação, PUC Minas.

---

## 1. Visão Geral do Experimento Atual

Este repositório implementa e compara a classificação computacional do **Transtorno do Espectro Autista (`ASD` / `TEA`)** versus **Desenvolvimento Típico (`TD`)** na **Fase 4 (Multi-Paradigma)** utilizando sinais de EEG do repositório público **SFARI_EEG multi-paradigm dataset (OpenNeuro `ds006780`)**.

O script principal atual — **[`09_comparativo_fase4_com_sem_ica.py`](09_comparativo_fase4_com_sem_ica.py)** — executa a avaliação pareada completa dos **18 modelos da Fase 4** (Especialistas Unimodais, Modelos Híbridos Tabulares, Deep Learning Topológico 3D `BrainNet-CNN` e 5 arquiteturas de Multi-Fusão) sob duas condições idênticas de pré-processamento:
1. **Sem ICA:** redução direta para os 19 eletrodos do Sistema Internacional 10-20.
2. **Com ICA em 64 Canais (`FastICA`):** limpeza de artefatos oculares verticais (`Fp1/Fp2`) e horizontais (`F7/F8`) sobre os 64 canais EEG antes da projeção para os 19 canais, acompanhada do teste estatístico de **Mann-Whitney** sobre os componentes removidos.

Toda a avaliação utiliza validação cruzada **5-Fold agrupada por participante (`GroupKFold`)** (sem vazamento entre treino e teste) e reporta exclusivamente **Precisão (*Precision*)**, **Recall (*Sensitivity*)** e **F1-Score** (`ASD`, `TD`, `Macro` e `Weighted`).

📄 **Documento completo com metodologia, arquitetura de cada modelo e tabelas para o artigo:** [`Artigo_Fase4_Modelos_e_Resultados_ICA.md`](Artigo_Fase4_Modelos_e_Resultados_ICA.md)

### Resumo dos Principais Resultados (`Precisão`, `Recall` e `F1-Score`)

| Modelo da Fase 4 | Condição | Limiar | Precisão ASD | Recall ASD | **F1-ASD** | **F1-TD** | **F1-Macro** | **F1-Weighted** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MultiFusao_1_Global`** | **Sem ICA** | Youden (`0,434`) | 81,69% | **92,06%** | **86,57%** | 75,00% | **80,78%** | **82,08%** |
| **`MultiFusao_2_Equilibrada`** | **Sem ICA** | `0,500` *(Youden = 0,500)* | **88,89%** | 76,19% | **82,05%** | **76,40%** | **79,23%** | **79,86%** |
| **`REST_Espectral_LogReg`** | **Sem ICA** | Youden (`0,605`) | 87,04% | 74,60% | **80,34%** | 74,16% | 77,25% | 77,94% |
| **`FAST_Hibrido_SVM`** | **Sem ICA** | Youden (`0,460`) | 73,97% | 88,52% | **80,60%** | 60,61% | 70,60% | 72,80% |
| **`REST_BrainNetCNN_3D`** | **Com ICA** | Youden (`0,508`) | 70,83% | **80,95%** | **75,56%** | 53,52% | 64,54% | 67,00% |
| **`REST_BrainNetCNN_3D`** | **Com ICA** | Fixo (`0,500`) | 69,86% | **80,95%** | **75,00%** | 51,43% | 63,21% | 65,85% |
| **`FAST_Hibrido_SVM`** | **Com ICA** | Youden (`0,523`) | 72,31% | 77,05% | **74,60%** | 56,76% | **65,68%** | **67,64%** |
| **`MultiFusao_3_DL_Hibrida`** | **Com ICA** | Youden (`0,550`) | **81,40%** | 55,56% | **66,04%** | **64,00%** | **65,02%** | **65,25%** |
| **`MultiFusao_3_DL_Hibrida`** | **Com ICA** | Fixo (`0,500`) | 75,00% | 66,67% | **70,59%** | 59,77% | **65,18%** | **66,39%** |

---

## 2. Passo a Passo para Rodar Somente o Último Script (`09_comparativo_fase4_com_sem_ica.py`)

### Passo 1: Clonar o Repositório e Configurar o Ambiente Virtual (`venv`)

Recomendado **Python 3.10 ou 3.11**. No terminal (PowerShell no Windows):

```powershell
git clone https://github.com/marcosVictorM/tcc2_EEG_TEA.git
cd tcc2_EEG_TEA

# Criar e ativar o ambiente virtual
python -m venv venv
.\venv\Scripts\activate
# (Em Linux/macOS: source venv/bin/activate)
```

### Passo 2: Instalar as Dependências

Com o ambiente `(venv)` ativo:

```powershell
pip install --upgrade pip
pip install numpy pandas scipy scikit-learn mne tensorflow matplotlib
```

### Passo 3: Escolher a Rota de Execução (O que Rodar Antes / Precisa de Extração?)

Como os arquivos brutos `.bdf` do OpenNeuro e os caches `.npy`/`.npz` não são versionados no Git (estão no `.gitignore`), siga **exatamente uma** das três rotas abaixo:

#### Rota A — Mais Rápida: Usar os Caches Prontos (~10 segundos, sem baixar o dataset bruto)
* **Precisa rodar extração antes?** **Não.**
* **O que copiar para a raiz do projeto (`TCC_EEG/`):**
  1. `cache_multi_paradigma.npz` (~29,3 MB) — contém tensores, vetores espectrais, features Riemannianas e OOFs `dl_oof_*` **Sem ICA**.
  2. `cache_multi_paradigma_com_ica.npz` (~23,2 MB) — contém os mesmos dados **Com ICA em 64 canais** + contagens de ICs removidos.
* **Comando único para rodar:**
  ```powershell
  python 09_comparativo_fase4_com_sem_ica.py
  ```

#### Rota B — Completa do Zero (a partir do dataset bruto OpenNeuro `ds006780`)
* **Precisa de nova extração?** **Sim**, em **duas etapas** (uma para o sinal **Sem ICA** e outra automática para o sinal **Com ICA em 64 canais**):
  1. Baixe o dataset **`ds006780`** no OpenNeuro (`https://openneuro.org/datasets/ds006780`).
  2. Abra [`config.py`](config.py) e edite a linha 10 (`DATASET_DIR`) apontando para a pasta baixada:
     ```python
     DATASET_DIR = r'D:\caminho\para\ds006780-download'
     ```
  3. **Limpe caches antigos** caso existam na pasta (veja a Seção 3 abaixo).
  4. **Execute primeiro a extração Sem ICA** (`01_extracao.py`):
     ```powershell
     python 01_extracao.py
     ```
     *Gera `X_features.npy` (~997,2 MB, formato `171.980 × 760`), `y_labels.npy` (~1,31 MB) e `metadata.csv` (~9,23 MB) para `rest`, `fast` e `assr`.*
  5. **Execute o script final** (`09_comparativo_fase4_com_sem_ica.py`):
     ```powershell
     python 09_comparativo_fase4_com_sem_ica.py
     ```
     *Na primeira execução sem caches `.npz`, ele automaticamente:*
     * Constrói `cache_multi_paradigma.npz` (Sem ICA) e treina a `BrainNet-CNN 3D` a partir do `X_features.npy`;
     * Lê diretamente os `.bdf` brutos em **64 canais**, aplica o `FastICA`, reconstrói os tensores/features, treina a `BrainNet-CNN 3D` pós-ICA e salva `cache_multi_paradigma_com_ica.npz` (~14 minutos na primeira vez; ~10 segundos nas execuções seguintes);
     * Imprime o teste de Mann-Whitney e todas as tabelas comparativas de Precisão, Recall e F1-Score.

> **Importante:** Para rodar o `09_comparativo_fase4_com_sem_ica.py`, **NÃO é necessário rodar** os scripts `02_treinamento_ml.py`, `03_treinamento_dl.py`, `04_graficos.py`, `05_fusao_multi_paradigma.py`, `06_extracao_7_paradigmas_5_bandas.py`, `07_estudo_diferencial_ablacao.py` nem `08_validacao_auditoria_blindada.py`.

#### Rota C — Já possui `X_features.npy`, `y_labels.npy` e `metadata.csv` válidos (Sem ICA), mas ainda não tem `cache_multi_paradigma_com_ica.npz`
* **Precisa rodar o `01_extracao.py` de novo?** **Não** (desde que o seu `X_features.npy` esteja atualizado — veja as verificações na Seção 3).
* **Precisa do dataset `.bdf` bruto configurado no `config.py`?** **Sim!** O arquivo `X_features.npy` possui apenas os **19 canais** já extraídos, portanto **não serve para rodar o ICA em 64 canais**. O `09_comparativo_fase4_com_sem_ica.py` vai ler `X_features.npy` para montar o lado **Sem ICA** e precisará acessar o `DATASET_DIR` com os `.bdf` originais para gerar `cache_multi_paradigma_com_ica.npz`.

---

## 3. Caches e Extrações Antigas que Podem Atrapalhar (Leia Antes de Rodar!)

Se você já rodou versões anteriores do projeto nesta pasta, **arquivos de extração ou cache antigos podem gerar resultados errados silenciosamente ou impedir o cálculo correto**. Confira a tabela abaixo:

| Arquivo na Pasta | Quando Ele Atrapalha / Causa Erro | O Que Fazer |
| :--- | :--- | :--- |
| **`X_features.npy`**, **`y_labels.npy`**, **`metadata.csv`** | **1)** Se foram extraídos antes da ativação do `EPOCH_OVERLAP = 1.0` (~86 mil épocas em vez de **171.980**);<br>**2)** Se contêm apenas `rest` (sem `fast` e `assr`), pois o `01_extracao.py` pula o que já está no `metadata.csv`, mas um arquivo antigo de outra base (56 sujeitos `.set`) quebra os grupos;<br>**3)** **CRÍTICO:** Se foram gerados numa branch onde alguém ligou `USAR_ICA = True` dentro do `01_extracao.py`, pois o bloco "Sem ICA" do `09` passaria a ler dados já filtrados por ICA! | Confira se `X_features.npy` tem shape `(171980, 760)` e foi gerado **Sem ICA**. Na dúvida, **apague os 3 arquivos** e rode `python 01_extracao.py` novamente. |
| **`cache_multi_paradigma.npz`** | **1)** Se foi gerado a partir de um `X_features.npy` antigo/incompleto ou contaminado por ICA, o `09` carregará o cache antigo direto e ignorará qualquer novo `X_features.npy`.<br>*(Obs.: se ele tiver sido gerado pelo `05_fusao_multi_paradigma.py` apenas sem as chaves `dl_oof_*`, o `09` agora completa automaticamente essas chaves.)* | Apague se você alterou o `X_features.npy` ou quer garantir reconstrução limpa dos dados **Sem ICA**. |
| **`cache_multi_paradigma_com_ica.npz`** | Se você alterar parâmetros de extração/ICA em `09_comparativo_fase4_com_sem_ica.py` ou no `config.py`, ele continuará carregando o arquivo antigo salvo em disco em vez de re-extrair dos `.bdf`. | Apague sempre que quiser forçar uma nova extração **Com ICA** dos arquivos `.bdf`. |
| `cache_7_paradigmas_5_bandas.npz` e arquivos `.png` | **Não atrapalham.** Pertencem às Fases 5 e 6 (`06`, `07`, `08`) e não são lidos pelo `09_comparativo_fase4_com_sem_ica.py`. | Pode manter normalmente na pasta. |

### Comando de Verificação Rápida dos Arquivos Atuais
Para conferir se o seu `X_features.npy` atual está no formato esperado antes de rodar o `09`:

```powershell
python -c "import numpy as np, pandas as pd; X=np.load('X_features.npy', mmap_mode='r'); df=pd.read_csv('metadata.csv'); print('Shape X:', X.shape); print(df.groupby('paradigma')['participante_id'].agg(['count','nunique']))"
```
Saída esperada para `X_features.npy` válido (Sem ICA): `Shape X: (171980, 760)`, com `rest` (`103` sujeitos / `36389` épocas), `fast` (`102` sujeitos / `88840` épocas) e `assr` (`96` sujeitos / `46751` épocas).

### Comando de Reset Limpo (Para Refazer Tudo do Zero sem Lixo de Cache)
Execute no PowerShell (dentro da pasta `TCC_EEG/`) caso queira apagar todos os caches da Fase 4 antes de rodar a **Rota B**:

```powershell
Remove-Item -ErrorAction SilentlyContinue X_features.npy, y_labels.npy, metadata.csv, cache_multi_paradigma.npz, cache_multi_paradigma_com_ica.npz
```
*(Em Linux/macOS: `rm -f X_features.npy y_labels.npy metadata.csv cache_multi_paradigma.npz cache_multi_paradigma_com_ica.npz`)*

Em seguida, rode em ordem:
```powershell
python 01_extracao.py
python 09_comparativo_fase4_com_sem_ica.py
```

---

## 4. Estrutura do Repositório

```text
TCC_EEG/
│
├── config.py                                      # Configurações globais (DATASET_DIR, canais 10-20, bandas, parâmetros)
├── 01_extracao.py                                 # Pré-requisito (Rota B): extração Sem ICA de REST, FAST e ASSR (.bdf)
├── 09_comparativo_fase4_com_sem_ica.py            # SCRIPT PRINCIPAL ATUAL: Fase 4 completa Sem ICA vs. Com ICA (64ch)
├── Artigo_Fase4_Modelos_e_Resultados_ICA.md       # Documento científico completo da Fase 4 (modelos, métodos e tabelas)
│
├── 02_treinamento_ml.py                           # Histórico (Fase 1): Machine Learning Clássico
├── 03_treinamento_dl.py                           # Histórico (Fases 2 e 3): BrainNet-CNN 3D isolada em REST
├── 04_graficos.py                                 # Histórico: geração de matrizes de confusão em PNG
├── 05_fusao_multi_paradigma.py                    # Histórico (Fase 4 original Sem ICA)
├── 06_extracao_7_paradigmas_5_bandas.py           # Histórico (Fase 5): extração dos 7 exames em 5 bandas
├── 07_estudo_diferencial_ablacao.py               # Histórico (Fase 5): estudo de ablação espectral e anatômica
├── 08_validacao_auditoria_blindada.py             # Histórico (Fase 6): auditoria sem canais oculares (15ch) em 10 sorteios
├── Documentacao_Processo.md                       # Histórico cronológico completo das Fases 1 a 6
├── Plano_TCC.md                                   # Planejamento inicial do TCC
├── *.png                                          # Figuras e matrizes geradas nas fases anteriores
├── .gitignore                                     # Ignora venv/, dataset/, *.npy, *.npz e metadata.csv
└── README.md                                      # Este guia de execução
```

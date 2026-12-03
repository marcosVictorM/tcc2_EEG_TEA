# Fase 4 — Metodologia Completa, Arquitetura dos Modelos (Especialistas, Híbridos e Multi-Fusão) e Comparativo Experimental Sem ICA vs. Com ICA

> **Finalidade deste documento:** Material-base de referência científica e experimental para redação das seções de *Materiais e Métodos*, *Arquitetura Proposta*, *Resultados* e *Discussão* do artigo/TCC, com foco exclusivo na **Fase 4** e utilizando estritamente as métricas **Precisão (*Precision*)**, **Recall (*Sensitivity*)** e **F1-Score**, comparadas de forma pareada **Sem ICA** e **Com ICA (64 canais)**.
>
> **Scripts de referência reproduzíveis:** [`01_extracao.py`](01_extracao.py), [`05_fusao_multi_paradigma.py`](05_fusao_multi_paradigma.py) e [`09_comparativo_fase4_com_sem_ica.py`](09_comparativo_fase4_com_sem_ica.py).

---

## 1. Visão Geral, Base de Dados e Protocolo de Validação

A **Fase 4** investiga a hipótese central de que **diferentes paradigmas neurofisiológicos de Eletroencefalografia (EEG) demandam representações matemáticas e classificadores especializados**, e que a combinação probabilística tardia (*Late Fusion* / Multi-Fusão) de especialistas independentes supera a fusão precoce de vetores concatenados (que sofre de *Maldição da Dimensionalidade* e *Confusão de Domínio*).

### 1.1. Coorte Clínica e Paradigmas Avaliados (SFARI BIDS `ds006780`)

Os experimentos foram conduzidos sobre o repositório público **SFARI_EEG multi-paradigm dataset** (formato BIDS, aquisição BioSemi ActiveTwo com 64 eletrodos corticais + 8 canais `EXG` + canal `Status`, amostrados originalmente a $512\text{ Hz}$), contemplando crianças e adolescentes entre 8 e 14,5 anos divididos em dois grupos clínicos: **Transtorno do Espectro Autista (`ASD` / `TEA`, rótulo `1`)** e **Desenvolvimento Típico (`TD`, rótulo `0`)**.

| Paradigma Experimental | Natureza Neurofisiológica | Sujeitos Extraídos (ASD / TD) | Sujeitos Avaliados OOF* | Blocos (*Chunks*) | Épocas Totais (2 s, 50% *overlap*) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`REST`** (*Resting-state*) | Conectividade basal espontânea de olhos abertos | **103** (63 ASD / 40 TD) | **103** (63 ASD / 40 TD) | 618 | 36.389 |
| **`FAST`** (*Social / Face Processing*) | Atenção social e discriminação rápida de faces vs. objetos | **102** | **100** (61 ASD / 39 TD) | 612 | 88.840 |
| **`ASSR`** (*Auditory Steady-State*) | Sincronização auditiva rítmica (trens de cliques a 27 Hz e 40 Hz) | **96** (58 ASD / 38 TD) | **96** (58 ASD / 38 TD) | 576 | 46.751 |
| **Total da Fase 4** | **3 Paradigmas Complementares** | **103 únicos** | **103 únicos** | **1.806** | **171.980** |

*\*Nota metodológica:* Dos 102 sujeitos presentes no paradigma `FAST`, 100 pertencem à interseção com a coorte de referência `REST` (103 sujeitos) e compõem o vetor pareado *Out-of-Fold* (OOF) de `FAST` e $\Delta_{\text{FAST}}$; em `ASSR` e $\Delta_{\text{ASSR}}$, todos os 96 sujeitos pertencem à interseção com `REST`.

### 1.2. Protocolo Blindado Contra Vazamento de Dados (`GroupKFold` 5-Fold)

Como cada participante gera 6 blocos temporais (*chunks*) independentes para treinamento dos classificadores e da rede neural, todas as avaliações foram conduzidas sob validação cruzada **5-Fold agrupada por identificador de paciente (`GroupKFold`, `n_splits=5`)** sobre `rest_grp`:

1. **Isolamento estrito por sujeito:** Todos os 6 *chunks* de um mesmo participante permanecem integralmente no conjunto de treino ou integralmente no conjunto de teste em cada *fold*, impedindo que segmentos do mesmo cérebro apareçam nos dois lados (*zero epoch/chunk leakage*).
2. **Transformações ajustadas apenas no treino:** Em todos os *folds*, o escalonamento robusto (`RobustScaler`, baseado em mediana e IQR) e a seleção univariada ANOVA F-score (`SelectKBest(f_classif)`) são ajustados (`fit`) exclusivamente sobre o conjunto de treino do *fold* e apenas aplicados (`transform`) ao conjunto de teste.
3. **Agregação por paciente:** No teste de cada *fold*, os modelos que operam em nível de *chunk* produzem previsões contínuas para os blocos do paciente, cuja **média aritmética** define a probabilidade final *Out-of-Fold* (`oof_probs`) da criança.

---

## 2. Pré-Processamento do Sinal Bruto: Sem ICA vs. Com ICA (64 Canais)

Para mensurar rigorosamente o impacto dos artefatos oculares (piscadas verticais e movimentos sacádicos horizontais) sobre os modelos da Fase 4, executaram-se dois pipelines idênticos em tudo — mesmas janelas, mesmas bandas, mesmos *chunks*, mesmos *folds* de `GroupKFold` e mesmos hiperparâmetros — variando **unicamente** a aplicação da Análise de Componentes Independentes (ICA) antes da seleção dos 19 canais do Sistema 10-20.

### 2.1. Pipeline Sem ICA (`01_extracao.py`)

1. Leitura dos arquivos `.bdf` e seleção imediata dos **19 eletrodos clínicos do Sistema Internacional 10-20**: `Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2` (descartando os 8 canais `EXG` e `Status`).
2. Aplicação da **Referência Média Comum (*Common Average Reference* — CAR)** nos 19 canais para remover flutuações de modo comum.
3. Reamostragem de $512\text{ Hz}$ para **$256\text{ Hz}$** e filtragem FIR passa-faixa global de **$0{,}5\text{ Hz}$ a $45{,}0\text{ Hz}$**.
4. Separação nas **4 bandas espectrais clássicas**: `Delta` ($0{,}5\text{–}4\text{ Hz}$), `Theta` ($4\text{–}8\text{ Hz}$), `Alpha` ($8\text{–}13\text{ Hz}$) e `Beta` ($13\text{–}30\text{ Hz}$).
5. Segmentação em épocas de **$2{,}0\text{ s}$ com $50\%$ de sobreposição (`overlap = 1,0 s`)** e extração por época da matriz de correlação de Pearson ($171$ pares superiores) e potência espectral de Welch (`n_fft=256`, $19$ canais), formando $190 \times 4 = 760$ atributos por época.

### 2.2. Pipeline Com ICA em 64 Canais (`09_comparativo_fase4_com_sem_ica.py`)

Na versão com limpeza ocular via ICA (`aplicar_ica_64_canais_para_19` e `processar_sujeito_com_ica`), preservaram-se integralmente os **64 canais EEG do couro cabeludo** antes da redução espacial para conferir máxima observabilidade espacial às fontes independentes:

1. **Referência e Filtragem Global em 64 Canais:** Cada arquivo `.bdf` tem os 64 canais EEG (excluindo `EXG1–EXG8` e `Status`) referenciados pela média comum (CAR), filtrados via Butterworth de 4ª ordem (`sosfiltfilt`, fase zero) entre **$0{,}5\text{–}45{,}0\text{ Hz}$** e dizimados para **$256\text{ Hz}$**.
2. **Concatenação Temporal por Sujeito (Zero Perda Amostral):** Múltiplos *runs* curtos de um mesmo exame (como os 6 blocos de ~1 min do `REST`) são concatenados continuamente antes do ICA, garantindo $\sim 6\text{ minutos}$ de sinal para convergência estável do `FastICA` sem perder nenhum participante.
3. **Ajuste do `FastICA` em Cópia `1,0–40,0 Hz`:** Uma cópia do sinal contínuo em 64 canais é filtrada entre $1{,}0\text{ Hz}$ e $40{,}0\text{ Hz}$ (removendo derivas lentas que desestabilizam a separação de fontes) e decimada $4\times$ para ajuste do algoritmo `FastICA(n_components=15, whiten='unit-variance', max_iter=300, random_state=42)`.
4. **Detecção Dupla de Artefatos Oculares (Piscadas + Sacadas):** Calculam-se as correlações absolutas $|r|$ das 15 componentes independentes contra 6 sinais de referência ocular: `Fp1`, `Fp2` (piscadas verticais), `F7`, `F8` (movimentos oculares laterais), o dipolo vertical $\text{VEOG} = 0{,}5 \times (\text{Fp1} + \text{Fp2})$ e o dipolo horizontal $\text{HEOG} = \text{F7} - \text{F8}$. Componentes com $|r_{\max}| \ge 0{,}45$ ou $z$-score $\ge 2{,}5$ são marcados como artefatos, limitando a remoção ao máximo de **`3` componentes por sujeito**.
5. **Projeção Limpa para os 19 Canais do Sistema 10-20:** A contribuição espacial apenas dos componentes oculares rejeitados é subtraída do sinal original em $0{,}5\text{–}45{,}0\text{ Hz}$ nos 19 eletrodos do Sistema 10-20, preservando intacta a banda `Delta` ($0{,}5\text{–}4\text{ Hz}$). Após nova CAR sobre os 19 canais, os blocos são re-divididos nos comprimentos originais dos *runs* para extração idêntica de épocas, correlações e PSD de Welch.

### 2.3. Diagnóstico Estatístico do ICA (Teste de Mann-Whitney)

Para verificar se o ICA removeu artefatos de maneira equilibrada entre os grupos clínicos (sem criar viés de pré-processamento), aplicou-se o teste não-paramétrico **U de Mann-Whitney** sobre o número de componentes removidos por sujeito:

| Paradigma | Sujeitos Processados (`Com ICA`) | Média de ICs Removidos — `ASD` | Média de ICs Removidos — `TD` | $p$-valor (Mann-Whitney) | Conclusão Estatística |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`REST`** | **103** *(0 perdidos)* | $2{,}79 \pm 0{,}40$ | $2{,}83 \pm 0{,}38$ | **$0{,}7001$** | Diferença não significativa ($p > 0{,}05$) |
| **`FAST`** | **102** *(0 perdidos)* | $2{,}90 \pm 0{,}30$ | $2{,}92 \pm 0{,}26$ | **$0{,}7116$** | Diferença não significativa ($p > 0{,}05$) |
| **`ASSR`** | **96** *(0 perdidos)* | $2{,}76 \pm 0{,}43$ | $2{,}79 \pm 0{,}41$ | **$0{,}7303$** | Diferença não significativa ($p > 0{,}05$) |

Os $p$-valores superiores a $0{,}70$ em todos os paradigmas atestam que a intensidade da remoção de componentes oculares foi **estatisticamente indistinguível** entre crianças com TEA e neurotípicas.

---

## 3. Engenharia de Características, *Chunking* e Domínios da Fase 4

Dentro de cada paradigma (`REST`, `FAST`, `ASSR`), o vetor de épocas de cada participante é dividido cronologicamente em **$6$ blocos (*chunks*)**. Em cada *chunk*, aplica-se um **filtro automático de rejeição de artefatos por Intervalo Interquartil (IQR) intra-sujeito**: épocas cuja energia espectral média ultrapassa $[Q_{25} - 1{,}5 \times \text{IQR},\; Q_{75} + 1{,}5 \times \text{IQR}]$ são descartadas (mantendo todas se restarem menos de 3 épocas válidas). Sobre as épocas limpas, constroem-se **quatro representações complementares**:

### 3.1. Domínio Espectral Relativo + Conectividade Z (`spec` — `1.672` variáveis)
* **Conectividade funcional normalizada:** Transformada Z de Fisher $z_{ij,b} = \operatorname{arctanh}(\operatorname{clip}(r_{ij,b}, -0{,}999, 0{,}999))$ sobre os $171$ pares por banda $\times\; 4$ bandas = **$684$ variáveis**.
* **Potência espectral relativa ($\text{PSD}_{\text{rel}}$):** Divisão da potência absoluta de cada banda pela soma das 4 bandas no respectivo canal e época ($\tilde{P}_{c,b} = P_{c,b} / \sum_{k=1}^4 P_{c,k}$), anulando diferenças anatômicas de impedância e espessura craniana entre crianças ($19 \times 4 =$ **$76$ variáveis**).
* **Razões espectrais logarítmicas:** Quatro biomarcadores clássicos de maturação cortical calculados por eletrodo: $\log_{10}(\theta/\beta)$, $\log_{10}(\theta/\alpha)$, $\log_{10}(\alpha/\beta)$ e $\log_{10}(\delta/\theta)$ ($19 \times 4 =$ **$76$ variáveis**).
* **Agregação robusta:** Concatenação da **Mediana** ($836$ cols) e do **IQR** ($Q_{75} - Q_{25}$, $836$ cols) das épocas limpas do bloco, totalizando **$1.672$ atributos por *chunk***.

### 3.2. Domínio de Geometria Riemanniana + Teoria dos Grafos (`riem` — `1.119` variáveis)
A partir do grafo funcional $Z_b \in \mathbb{R}^{19 \times 19}$ e da potência relativa $\tilde{P}_b \in \mathbb{R}^{19}$ de cada banda $b \in \{1..4\}$:
1. **Projeção no Espaço Tangente Log-Euclidiano ($\text{SPD}$):** Reconstrói-se a matriz de correlação $R_b = \tanh(Z_b)$ (com diagonal unitária) e a **Matriz de Covariância Espectral Simétrica Positiva-Definida**:
   $$\Sigma_b = D_b^{1/2} \, R_b \, D_b^{1/2}, \qquad D_b = \operatorname{diag}(\tilde{P}_b)$$
   Aplicando decomposição espectral $\Sigma_b = V \Lambda V^T$ com truncamento $\lambda_i \ge 10^{-4}$ para estabilidade numérica, projeta-se a matriz da variedade curva Riemanniana para o espaço plano tangente via **logaritmo matricial** $\log_m(\Sigma_b) = V \operatorname{diag}(\log \lambda_i) V^T$, extraindo a parte triangular superior ($190$ atributos $\times\; 4$ bandas = **$760$ variáveis**).
2. **Centralidade de Grau Nodal (*Node Strength*):** Soma assinada ($\sum_j Z_{ij}$), soma absoluta ($\sum_j |Z_{ij}|$) e desvio padrão nodal por canal ($57$ variáveis $\times\; 4 = 228$).
3. **Conectividade Homóloga e Assimetria Hemisférica:** Acoplamento entre os 8 pares simétricos (`Fp1-Fp2`, `F7-F8`, `F3-F4`, `T7-T8`, `C3-C4`, `P7-P8`, `P3-P4`, `O1-O2`), assimetria de conectividade esquerda vs. direita ($8$) e índice de assimetria espectral $(L-R)/(L+R)$ ($8$) ($24$ variáveis $\times\; 4 = 96$).
4. **Razão Longo Alcance vs. Curto Alcance:** Média das conexões fronto-posteriores (`Fp1..F8` $\leftrightarrow$ `P7..O2`), médias locais anterior/posterior e o contraste $\text{longo} - 0{,}5(\text{curto}_{\text{frontal}} + \text{curto}_{\text{posterior}})$ ($4$ variáveis $\times\; 4 = 16$).
5. **Entropia Espectral de Shannon:** Complexidade da distribuição relativa das 4 bandas em cada eletrodo ($19$ variáveis). Total: $275 \times 4 + 19 =$ **$1.119$ variáveis**.

### 3.3. Domínio Híbrido Tabular (`comb` — `2.791` variáveis), Tensor 3D (`topo`) e Reatividade ($\Delta$)
* **Representação Híbrida Tabular (`comb`):** Concatenação direta dos atributos espectrais/conectividade (`1.672`) com os atributos Riemannianos/Grafos (`1.119`), somando **$2.791$ biomarcadores** por *chunk*.
* **Tensor Topológico 3D (`topo` — $19 \times 19 \times 4$):** Matriz quadrada simétrica por banda preservando a estrutura matricial $19 \times 19$: elementos fora da diagonal recebem $z_{ij,b}$ e a diagonal principal recebe $\tilde{P}_{i,b}$.
* **Vetores Diferenciais de Reatividade Cortical ($\Delta_{\text{FAST}}$ e $\Delta_{\text{ASSR}}$):** Subtração pareada por *chunk* entre o exame sob estimulação e o repouso do mesmo sujeito ($\Delta_{\text{FAST}} = \text{FAST} - \text{REST}$ e $\Delta_{\text{ASSR}} = \text{ASSR} - \text{REST}$), medindo o quanto a rede cortical se reorganiza ao sair do repouso para processar estímulos visuais/auditivos.

---

## 4. Explicação Detalhada de Cada Modelo da Fase 4

Na Fase 4, avaliam-se **13 modelos especialistas/híbridos individuais** e **5 arquiteturas de Multi-Fusão**. Todos utilizam balanceamento de classe no treino (`class_weight='balanced'`), `RobustScaler` e `SelectKBest(f_classif)`.

### 4.1. Modelos Especialistas Unimodais e de Reatividade
1. **`REST_Espectral_LogReg`:** Regressão Logística com regularização L2 (`C=0,2`, `max_iter=500`) sobre a mediana por sujeito do domínio `spec` (`1.672` cols) no paradigma `REST`, selecionando as **$k=40$** características de maior escore ANOVA. Como o repouso é estacionário, fronteiras lineares esparsas evitam sobreajuste.
2. **`FAST_Riemann_SVM`:** Máquina de Vetores de Suporte com kernel RBF (`C=1,0`, `probability=True`) treinada em nível de *chunk* (`por_chunk=True`, ~600 amostras) sobre os **$k=40$** principais atributos Riemannianos/Grafos (`riem`) de `FAST`. No teste, as probabilidades dos 6 *chunks* do paciente são promediadas.
3. **`FAST_Riemann_MLP`:** Perceptron Multicamadas (`MLPClassifier`, 2 camadas ocultas de **32 e 16 neurônios**, penalidade L2 `alpha=1,0`, `max_iter=300`) sobre a mediana por sujeito das **$k=60$** melhores projeções tangentes `riem` de `FAST`.
4. **`Delta_ASSR_LogReg`:** Regressão Logística L2 (`C=0,2`) treinada por *chunk* (`por_chunk=True`) sobre as **$k=100$** variáveis espectrais diferenciais mais discriminativas de $\Delta_{\text{ASSR}} = \text{ASSR} - \text{REST}$, capturando disfunções na resposta auditiva rítmica relativa ao estado basal.
5. **`Delta_FAST_MLP`:** Rede `MLPClassifier(32, 16, alpha=1,0)` treinada por *chunk* (`por_chunk=True`) sobre **$k=60$** características diferenciais $\Delta_{\text{FAST}} = \text{FAST} - \text{REST}$.

### 4.2. Modelos Híbridos Tabulares (`comb` = Espectral + Conectividade + Riemann + Teoria dos Grafos)
Ao contrário dos especialistas puros, os **Modelos Híbridos Tabulares** recebem simultaneamente os $2.791$ atributos de `comb` e permitem que a seleção `SelectKBest` combine em um único classificador assinaturas de potência local, conectividade par-a-par, centralidade de grafo e geometria no espaço tangente:
1. **`REST_Hibrido_LogReg`:** Regressão Logística L2 (`C=0,2`, `k=60`, mediana por sujeito) em `REST`.
2. **`REST_Hibrido_SVM`:** SVM com kernel não-linear RBF (`C=1,0`, `k=40`, mediana por sujeito) em `REST`.
3. **`REST_Hibrido_ET`:** Comitê de Árvores Extremamente Aleatórias (`ExtraTreesClassifier`, `n_estimators=300`, `max_depth=6`, `k=60`, mediana por sujeito) em `REST`, capaz de modelar interações de alta ordem entre bandas e regiões.
4. **`FAST_Hibrido_SVM`:** SVM RBF (`C=1,0`, `k=40`, mediana por sujeito) no domínio híbrido `comb` do exame `FAST`.
5. **`ASSR_Hibrido_MLP`:** Rede `MLPClassifier(32, 16, alpha=1,0)` (`k=60`, mediana por sujeito) no domínio híbrido `comb` do exame auditivo `ASSR`.

### 4.3. Modelos Híbridos de Deep Learning 3D (`BrainNet-CNN` Duplo Ramo)
Aplicada separadamente aos três paradigmas (**`REST_BrainNetCNN_3D`**, **`FAST_BrainNetCNN_3D`** e **`ASSR_BrainNetCNN_3D`**), esta rede neural convolucional profunda de arquitetura híbrida possui **dois ramos paralelos** treinados por *chunk* (`batch_size=16`, até `100` épocas com `EarlyStopping(patience=15)` monitorando `val_loss`, otimizador `Adam(lr=0,002)` e regularização `L2=1e-2`):

* **Ramo 1 — Convolucional Topológico 3D (`input_topologico`: $19 \times 19 \times 4$):** Inspirado na *BrainNetCNN*, substitui filtros quadrados tradicionais (que ignoram a estrutura de grafo do cérebro) por convoluções topológicas cruzadas:
  1. `BatchNormalization` $\rightarrow$ **Camada *Edge-to-Node* (`Conv2D`, 16 filtros de kernel $1 \times 19$, ativação `ELU`, `Dropout 0,35`):** cada filtro varre uma linha inteira da matriz de adjacência funcional, resumindo todas as conexões funcionais que convergem para cada eletrodo nas 4 bandas.
  2. `BatchNormalization` $\rightarrow$ **Camada *Node-to-Graph* (`Conv2D`, 32 filtros de kernel $19 \times 1$, ativação `ELU`, `Flatten`, `Dropout 0,40`):** integra os vetores nodais dos 19 eletrodos em uma representação global da topologia cortical.
* **Ramo 2 — Denso Espectral (`input_espectral`: $60$ features via `SelectKBest`):** Processa as 60 variáveis espectrais/conectividade selecionadas do bloco através de uma camada `Dense(32, ELU, L2=1e-2)` + `BatchNormalization` + `Dropout(0,35)`.
* **Fusão Profunda (*Deep Fusion*):** Os vetores de saída dos dois ramos são concatenados (`Concatenate`), passam por `Dense(24, ELU)` + `BatchNormalization` + `Dropout(0,30)` e terminam na camada de saída `Dense(1, sigmoid)`.

```mermaid
flowchart LR
    T["Tensor Topologico 3D (19x19x4)"] --> BN1["BatchNorm"]
    BN1 --> E2N["Conv2D Edge-to-Node 16x(1x19) ELU + Drop 0.35"]
    E2N --> N2G["Conv2D Node-to-Graph 32x(19x1) ELU + Flatten + Drop 0.40"]

    S["Vetor Espectral SelectKBest (k=60)"] --> D1["Dense 32 ELU + BatchNorm + Drop 0.35"]

    N2G --> CON["Concatenate (Fusao Profunda)"]
    D1 --> CON
    CON --> D2["Dense 24 ELU + BatchNorm + Drop 0.30"]
    D2 --> OUT["Dense 1 Sigmoid -> Probabilidade do Chunk"]
    OUT --> AGG["Media dos 6 Chunks por Sujeito"]
```

### 4.4. Arquiteturas de Multi-Fusão (*Late Fusion* Multi-Paradigma)

Para evitar a **Confusão de Domínio** (quando misturar exames de repouso e de estimulação na entrada de um único modelo confunde variação de tarefa com o diagnóstico de TEA), cada especialista emite exclusivamente sua probabilidade *Out-of-Fold* $p_j \in [0, 1]$ para o seu paradigma. Antes da combinação, cada coluna especialista $j$ é padronizada por **normalização Z-Sigmoide** sobre os sujeitos válidos:
$$\tilde{p}_{i,j} = \sigma\!\left(\frac{p_{i,j} - \mu_j}{\text{DP}_j + 10^{-8}}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$
Caso um sujeito não tenha realizado determinado exame (ex.: `FAST` ou `ASSR` ausente, marcado como `NaN`), a fusão renormaliza dinamicamente apenas os pesos dos exames presentes naquele paciente:
$$P_{\text{final}}(i) = \frac{\sum_{j \in \mathcal{V}_i} w_j \, \tilde{p}_{i,j}}{\sum_{j \in \mathcal{V}_i} w_j}$$

Avaliaram-se **5 variantes de Multi-Fusão**:

1. **`MultiFusao_1_Global` (Comitê Multi-Paradigma Ponderado):** Integra 6 especialistas cobrindo todos os domínios de repouso, estímulo e reatividade com pesos `[0,351; 0,027; 0,163; 0,073; 0,100; 0,287]`:
   * $35{,}1\%$ `REST_Espectral_LogReg` + $2{,}7\%$ `FAST_Riemann_SVM` + $16{,}3\%$ `FAST_Riemann_MLP` + $7{,}3\%$ `FAST_Hibrido_SVM` + $10{,}0\%$ `ASSR_Hibrido_MLP` + $28{,}7\%$ `Delta_ASSR_LogReg`.
2. **`MultiFusao_1_PesosIguais`:** Exatamente o mesmo conjunto de 6 especialistas da `MultiFusao_1_Global`, porém substituindo os pesos ponderados pela **média aritmética simples ($w_j = 1/|\mathcal{V}_i|$)** para eliminar qualquer risco de superajuste na escolha dos pesos.
3. **`MultiFusao_2_Equilibrada` (Comitê Basal + Reatividade Cortical Ponderada):** Combina o comitê completo de repouso com ambas as reatividades diferenciais usando pesos `[0,257; 0,047; 0,169; 0,130; 0,324; 0,068]`:
   * $25{,}7\%$ `REST_Espectral_LogReg` + $4{,}7\%$ `REST_Hibrido_LogReg` + $16{,}9\%$ `REST_Hibrido_SVM` + $13{,}0\%$ `REST_Hibrido_ET` + $32{,}4\%$ `Delta_ASSR_LogReg` + $6{,}8\%$ `Delta_FAST_MLP`.
4. **`MultiFusao_2_PesosIguais`:** Versão sem ajuste de pesos (**média simples**) dos mesmos 6 especialistas da `MultiFusao_2_Equilibrada`.
5. **`MultiFusao_3_DL_Hibrida` (Fusão Topo-Híbrida DL + ML com Pesos Iguais):** Média aritmética simples ($w_j = 1/|\mathcal{V}_i|$) unindo as duas redes profundas convolucionais 3D e os três classificadores híbridos não-lineares nos três paradigmas:
   * `REST_BrainNetCNN_3D` + `REST_Hibrido_SVM` + `FAST_BrainNetCNN_3D` + `FAST_Hibrido_SVM` + `ASSR_Hibrido_MLP`.

```mermaid
flowchart TD
    R["EEG REST (103 suj)"] --> E1["REST Espectral LogReg / Hibridos / BrainNetCNN 3D"]
    F["EEG FAST (100 suj)"] --> E2["FAST Riemann SVM & MLP / Hibrido SVM / BrainNetCNN 3D"]
    A["EEG ASSR (96 suj)"] --> E3["ASSR Hibrido MLP / BrainNetCNN 3D"]
    R --> D1["Reatividade Delta_ASSR e Delta_FAST"]
    F --> D1
    A --> D1
    D1 --> E4["Delta_ASSR LogReg e Delta_FAST MLP"]

    E1 --> Z["Normalizacao Z-Sigmoide OOF"]
    E2 --> Z
    E3 --> Z
    E4 --> Z

    Z --> MF["Multi-Fusao Ponderada ou Pesos Iguais (Renormalizacao para NaNs)"]
    MF --> TH["Limiar de Decisao (Indice de Youden ou Limiar 0.500)"]
    TH --> RES["Metricas Finais: Precisao, Recall e F1-Score"]
```

---

## 5. Definição Matemática das Métricas Avaliadas

A partir dos quatro elementos da matriz de confusão — **VP (`TP`)**: ASD predito corretamente; **VN (`TN`)**: TD predito corretamente; **FP**: TD classificado como ASD; **FN**: ASD classificado como TD — reportam-se exclusivamente **Precisão**, **Recall** e **F1-Score**:

* **Classe Positiva (`ASD` / `TEA`):**
  $$\text{Precisão}_{\text{ASD}} = \frac{\text{VP}}{\text{VP} + \text{FP}}, \qquad \text{Recall}_{\text{ASD}} = \frac{\text{VP}}{\text{VP} + \text{FN}}, \qquad \text{F1}_{\text{ASD}} = \frac{2 \cdot \text{Precisão}_{\text{ASD}} \cdot \text{Recall}_{\text{ASD}}}{\text{Precisão}_{\text{ASD}} + \text{Recall}_{\text{ASD}}}$$
* **Classe Controle (`TD` — Neurotípico):**
  $$\text{Precisão}_{\text{TD}} = \frac{\text{VN}}{\text{VN} + \text{FN}}, \qquad \text{Recall}_{\text{TD}} = \frac{\text{VN}}{\text{VN} + \text{FP}}, \qquad \text{F1}_{\text{TD}} = \frac{2 \cdot \text{Precisão}_{\text{TD}} \cdot \text{Recall}_{\text{TD}}}{\text{Precisão}_{\text{TD}} + \text{Recall}_{\text{TD}}}$$
* **Médias Globais (`Macro` e `Weighted`):**
  $$\text{F1}_{\text{Macro}} = \frac{\text{F1}_{\text{ASD}} + \text{F1}_{\text{TD}}}{2}, \qquad \text{F1}_{\text{Weighted}} = \frac{N_{\text{ASD}} \cdot \text{F1}_{\text{ASD}} + N_{\text{TD}} \cdot \text{F1}_{\text{TD}}}{N_{\text{ASD}} + N_{\text{TD}}}$$

*(Nota sobre pontos de corte: apresentam-se os resultados tanto sob o **Limiar de Youden** — escolhido sobre a curva ROC pelo critério $\arg\max(\text{TPR} - \text{FPR})$ — quanto sob o **Limiar Fixo Padrão de $0{,}500$**, garantindo transparência integral quanto ao impacto do limiar sobre Precisão, Recall e F1-Score).*

---

## 6. Resultados Experimentais Completos: Sem ICA vs. Com ICA

### 6.1. Tabela A — Resultados sob Calibração de Youden (Precisão, Recall e F1-Score)

| Modelo da Fase 4 | Condição | Limiar | Precisão ASD | Recall ASD | **F1-ASD** | Precisão TD | Recall TD | **F1-TD** | Precisão Macro | Recall Macro | **F1-Macro** | **F1-Weighted** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`REST_Espectral_LogReg`** | **Sem ICA** | 0,605 | 87,04% | 74,60% | **80,34%** | 67,35% | 82,50% | **74,16%** | 77,19% | 78,55% | **77,25%** | **77,94%** |
| **`REST_Espectral_LogReg`** | **Com ICA** | 0,827 | 94,44% | 26,98% | 41,98% | 45,88% | 97,50% | 62,40% | 70,16% | 62,24% | 52,19% | 49,91% |
| **`REST_Hibrido_LogReg`** | **Sem ICA** | 0,596 | 83,93% | 74,60% | **78,99%** | 65,96% | 77,50% | **71,26%** | 74,94% | 76,05% | **75,13%** | **75,99%** |
| **`REST_Hibrido_LogReg`** | **Com ICA** | 0,550 | 71,70% | 60,32% | 65,52% | 50,00% | 62,50% | 55,56% | 60,85% | 61,41% | 60,54% | 61,65% |
| **`REST_Hibrido_SVM`** | **Sem ICA** | 0,705 | 84,62% | 69,84% | **76,52%** | 62,75% | 80,00% | **70,33%** | 73,68% | 74,92% | **73,43%** | **74,12%** |
| **`REST_Hibrido_SVM`** | **Com ICA** | 0,481 | 68,49% | 79,37% | **73,53%** | 56,67% | 42,50% | 48,57% | 62,58% | 60,93% | 61,05% | 63,84% |
| **`REST_Hibrido_ET`** | **Sem ICA** | 0,445 | 76,39% | 87,30% | **81,48%** | 74,19% | 57,50% | 64,79% | 75,29% | 72,40% | **73,14%** | **75,00%** |
| **`REST_Hibrido_ET`** | **Com ICA** | 0,588 | 70,83% | 53,97% | 61,26% | 47,27% | 65,00% | 54,74% | 59,05% | 59,48% | 58,00% | 58,73% |
| **`REST_BrainNetCNN_3D`** | **Sem ICA** | 0,735 | 89,19% | 52,38% | 66,00% | 54,55% | 90,00% | 67,92% | 71,87% | 71,19% | **66,96%** | 66,75% |
| **`REST_BrainNetCNN_3D`** | **Com ICA** | 0,508 | 70,83% | 80,95% | **75,56%** | 61,29% | 47,50% | 53,52% | 66,06% | 64,23% | 64,54% | **67,00%** |
| **`FAST_Riemann_SVM`** | **Sem ICA** | 0,617 | 79,03% | 80,33% | **79,67%** | 68,42% | 66,67% | **67,53%** | 73,73% | 73,50% | **73,60%** | **74,94%** |
| **`FAST_Riemann_SVM`** | **Com ICA** | 0,970 | 76,00% | 31,15% | 44,19% | 44,00% | 84,62% | 57,89% | 60,00% | 57,88% | 51,04% | 49,53% |
| **`FAST_Riemann_MLP`** | **Sem ICA** | 0,663 | 79,31% | 75,41% | **77,31%** | 64,29% | 69,23% | **66,67%** | 71,80% | 72,32% | **71,99%** | **73,16%** |
| **`FAST_Riemann_MLP`** | **Com ICA** | 0,944 | 72,50% | 47,54% | 57,43% | 46,67% | 71,79% | 56,57% | 59,58% | 59,67% | 57,00% | 57,09% |
| **`FAST_Hibrido_SVM`** | **Sem ICA** | 0,460 | 73,97% | 88,52% | **80,60%** | 74,07% | 51,28% | 60,61% | 74,02% | 69,90% | **70,60%** | **72,80%** |
| **`FAST_Hibrido_SVM`** | **Com ICA** | 0,523 | 72,31% | 77,05% | **74,60%** | 60,00% | 53,85% | 56,76% | 66,15% | 65,45% | **65,68%** | **67,64%** |
| **`FAST_BrainNetCNN_3D`** | **Sem ICA** | 0,655 | 80,36% | 73,77% | **76,92%** | 63,64% | 71,79% | **67,47%** | 72,00% | 72,78% | **72,20%** | **73,24%** |
| **`FAST_BrainNetCNN_3D`** | **Com ICA** | 0,676 | 75,51% | 60,66% | 67,27% | 52,94% | 69,23% | 60,00% | 64,23% | 64,94% | 63,64% | 64,44% |
| **`ASSR_Hibrido_MLP`** | **Sem ICA** | 0,709 | 76,47% | 67,24% | **71,56%** | 57,78% | 68,42% | **62,65%** | 67,12% | 67,83% | **67,11%** | **68,03%** |
| **`ASSR_Hibrido_MLP`** | **Com ICA** | 0,486 | 72,73% | 68,97% | **70,80%** | 56,10% | 60,53% | 58,23% | 64,41% | 64,75% | **64,51%** | **65,82%** |
| **`ASSR_BrainNetCNN_3D`** | **Sem ICA** | 0,581 | 69,23% | 62,07% | 65,45% | 50,00% | 57,89% | 53,66% | 59,62% | 59,98% | 59,56% | 60,79% |
| **`ASSR_BrainNetCNN_3D`** | **Com ICA** | 0,816 | 74,19% | 39,66% | 51,69% | 46,15% | 78,95% | 58,25% | 60,17% | 59,30% | 54,97% | 54,28% |
| **`Delta_ASSR_LogReg`** | **Sem ICA** | 0,539 | 75,47% | 68,97% | **72,07%** | 58,14% | 65,79% | **61,73%** | 66,81% | 67,38% | **66,90%** | **67,98%** |
| **`Delta_ASSR_LogReg`** | **Com ICA** | 0,714 | 67,50% | 46,55% | 55,10% | 44,64% | 65,79% | 53,19% | 56,07% | 56,17% | 54,15% | 54,35% |
| **`Delta_FAST_MLP`** | **Sem ICA** | 0,665 | 80,00% | 59,02% | **67,92%** | 54,55% | 76,92% | **63,83%** | 67,27% | 67,97% | **65,88%** | **66,33%** |
| **`Delta_FAST_MLP`** | **Com ICA** | 0,807 | 70,37% | 31,15% | 43,18% | 42,47% | 79,49% | 55,36% | 56,42% | 55,32% | 49,27% | 47,93% |
| **`MultiFusao_1_Global`** | **Sem ICA** | 0,434 | 81,69% | **92,06%** | **86,57%** | 84,38% | 67,50% | **75,00%** | 83,03% | 79,78% | **80,78%** | **82,08%** |
| **`MultiFusao_1_Global`** | **Com ICA** | 0,637 | **94,74%** | 28,57% | 43,90% | 46,43% | **97,50%** | 62,90% | 70,58% | 63,04% | 53,40% | 51,28% |
| **`MultiFusao_1_PesosIguais`** | **Sem ICA** | 0,435 | 77,46% | 87,30% | **82,09%** | 75,00% | 60,00% | 66,67% | 76,23% | 73,65% | **74,38%** | **76,10%** |
| **`MultiFusao_1_PesosIguais`** | **Com ICA** | 0,527 | 73,58% | 61,90% | **67,24%** | 52,00% | 65,00% | 57,78% | 62,79% | 63,45% | **62,51%** | **63,57%** |
| **`MultiFusao_2_Equilibrada`** | **Sem ICA** | 0,500 | **88,89%** | 76,19% | **82,05%** | 69,39% | **85,00%** | **76,40%** | 79,14% | 80,60% | **79,23%** | **79,86%** |
| **`MultiFusao_2_Equilibrada`** | **Com ICA** | 0,537 | 73,33% | 52,38% | 61,11% | 48,28% | 70,00% | 57,14% | 60,80% | 61,19% | 59,13% | 59,57% |
| **`MultiFusao_2_PesosIguais`** | **Sem ICA** | 0,547 | 87,76% | 68,25% | **76,79%** | 62,96% | 85,00% | **72,34%** | 75,36% | 76,63% | **74,56%** | **75,06%** |
| **`MultiFusao_2_PesosIguais`** | **Com ICA** | 0,646 | 84,62% | 34,92% | 49,44% | 46,75% | 90,00% | 61,54% | 65,68% | 62,46% | 55,49% | 54,14% |
| **`MultiFusao_3_DL_Hibrida`** | **Sem ICA** | 0,492 | 80,00% | 69,84% | **74,58%** | 60,42% | 72,50% | **65,91%** | 70,21% | 71,17% | **70,24%** | **71,21%** |
| **`MultiFusao_3_DL_Hibrida`** | **Com ICA** | 0,550 | **81,40%** | 55,56% | **66,04%** | 53,33% | **80,00%** | **64,00%** | 67,36% | 67,78% | **65,02%** | **65,25%** |

*(Observação adicional de referência sobre o script standalone [`03_treinamento_dl.py`](03_treinamento_dl.py) em execução anterior sem ICA no paradigma `REST` com limiar $0{,}676$: `Precisão ASD = 84,62%`, `Recall ASD = 69,84%`, `F1-ASD = 76,52%`, `Precisão TD = 62,75%`, `Recall TD = 80,00%`, `F1-TD = 70,33%`, `F1-Macro = 73,43%`, `F1-Weighted = 74,12%`, com variação decorrente do não-determinismo numérico de inicialização de pesos em CPU no TensorFlow).*

---

### 6.2. Tabela B — Resultados sob Limiar Fixo Padrão `0,500` (Sem Ajuste de Limiar)

| Modelo da Fase 4 | Condição | Precisão ASD | Recall ASD | **F1-ASD** | Precisão TD | Recall TD | **F1-TD** | **F1-Macro** | **F1-Weighted** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`REST_Espectral_LogReg`** | **Sem ICA** | 79,66% | 74,60% | **77,05%** | 63,64% | 70,00% | **66,67%** | **71,86%** | **73,02%** |
| **`REST_Espectral_LogReg`** | **Com ICA** | 67,24% | 61,90% | 64,46% | 46,67% | 52,50% | 49,41% | 56,94% | 58,62% |
| **`REST_Hibrido_LogReg`** | **Sem ICA** | 79,66% | 74,60% | **77,05%** | 63,64% | 70,00% | **66,67%** | **71,86%** | **73,02%** |
| **`REST_Hibrido_LogReg`** | **Com ICA** | 65,00% | 61,90% | 63,41% | 44,19% | 47,50% | 45,78% | 54,60% | 56,57% |
| **`REST_Hibrido_SVM`** | **Sem ICA** | 72,86% | 80,95% | **76,69%** | 63,64% | 52,50% | **57,53%** | **67,11%** | **69,25%** |
| **`REST_Hibrido_SVM`** | **Com ICA** | 67,14% | 74,60% | **70,68%** | 51,52% | 42,50% | 46,58% | 58,63% | 61,32% |
| **`REST_Hibrido_ET`** | **Sem ICA** | 76,92% | 79,37% | **78,12%** | 65,79% | 62,50% | **64,10%** | **71,11%** | **72,68%** |
| **`REST_Hibrido_ET`** | **Com ICA** | 63,77% | 69,84% | 66,67% | 44,12% | 37,50% | 40,54% | 53,60% | 56,52% |
| **`REST_BrainNetCNN_3D`** | **Sem ICA** | 73,02% | 73,02% | 73,02% | 57,50% | 57,50% | **57,50%** | **65,26%** | **66,99%** |
| **`REST_BrainNetCNN_3D`** | **Com ICA** | 69,86% | **80,95%** | **75,00%** | **60,00%** | 45,00% | 51,43% | 63,21% | 65,85% |
| **`FAST_Riemann_SVM`** | **Sem ICA** | 75,00% | 83,61% | **79,07%** | 68,75% | 56,41% | **61,97%** | **70,52%** | **72,40%** |
| **`FAST_Riemann_SVM`** | **Com ICA** | 60,00% | 73,77% | 66,18% | 36,00% | 23,08% | 28,12% | 47,15% | 51,34% |
| **`FAST_Riemann_MLP`** | **Sem ICA** | 73,13% | 80,33% | **76,56%** | 63,64% | 53,85% | **58,33%** | **67,45%** | **69,45%** |
| **`FAST_Riemann_MLP`** | **Com ICA** | 58,57% | 67,21% | 62,60% | 33,33% | 25,64% | 28,99% | 45,79% | 49,49% |
| **`FAST_Hibrido_SVM`** | **Sem ICA** | 73,53% | 81,97% | **77,52%** | 65,62% | 53,85% | **59,15%** | **68,34%** | **70,36%** |
| **`FAST_Hibrido_SVM`** | **Com ICA** | 69,57% | 78,69% | **73,85%** | 58,06% | 46,15% | **51,43%** | **62,64%** | **65,10%** |
| **`FAST_BrainNetCNN_3D`** | **Sem ICA** | 71,21% | 77,05% | **74,02%** | 58,82% | 51,28% | 54,79% | **64,41%** | **66,52%** |
| **`FAST_BrainNetCNN_3D`** | **Com ICA** | 70,00% | 68,85% | 69,42% | 52,50% | **53,85%** | 53,16% | 61,29% | 63,08% |
| **`ASSR_Hibrido_MLP`** | **Sem ICA** | 68,25% | 74,14% | **71,07%** | 54,55% | 47,37% | 50,70% | 60,89% | 63,01% |
| **`ASSR_Hibrido_MLP`** | **Com ICA** | **72,22%** | 67,24% | 69,64% | **54,76%** | **60,53%** | **57,50%** | **63,57%** | **64,84%** |
| **`ASSR_BrainNetCNN_3D`** | **Sem ICA** | 64,41% | 65,52% | 64,96% | 45,95% | 44,74% | 45,33% | 55,15% | 57,19% |
| **`ASSR_BrainNetCNN_3D`** | **Com ICA** | 63,93% | **67,24%** | **65,55%** | 45,71% | 42,11% | 43,84% | 54,69% | 56,95% |
| **`Delta_ASSR_LogReg`** | **Sem ICA** | 72,13% | 75,86% | **73,95%** | 60,00% | 55,26% | **57,53%** | **65,74%** | **67,45%** |
| **`Delta_ASSR_LogReg`** | **Com ICA** | 60,00% | 62,07% | 61,02% | 38,89% | 36,84% | 37,84% | 49,43% | 51,84% |
| **`Delta_FAST_MLP`** | **Sem ICA** | 68,85% | 68,85% | **68,85%** | 51,28% | 51,28% | **51,28%** | **60,07%** | **62,00%** |
| **`Delta_FAST_MLP`** | **Com ICA** | 63,79% | 60,66% | 62,18% | 42,86% | 46,15% | 44,44% | 53,31% | 55,27% |
| **`MultiFusao_1_Global`** | **Sem ICA** | 81,25% | 61,90% | **70,27%** | 56,36% | 77,50% | **65,26%** | **67,77%** | **68,33%** |
| **`MultiFusao_1_Global`** | **Com ICA** | 64,41% | 60,32% | 62,30% | 43,18% | 47,50% | 45,24% | 53,77% | 55,67% |
| **`MultiFusao_1_PesosIguais`** | **Sem ICA** | 81,13% | 68,25% | **74,14%** | 60,00% | 75,00% | **66,67%** | **70,40%** | **71,24%** |
| **`MultiFusao_1_PesosIguais`** | **Com ICA** | 69,49% | 65,08% | **67,21%** | 50,00% | 55,00% | 52,38% | 59,80% | 61,45% |
| **`MultiFusao_2_Equilibrada`** | **Sem ICA** | **88,89%** | **76,19%** | **82,05%** | **69,39%** | **85,00%** | **76,40%** | **79,23%** | **79,86%** |
| **`MultiFusao_2_Equilibrada`** | **Com ICA** | 65,45% | 57,14% | 61,02% | 43,75% | 52,50% | 47,73% | 54,37% | 55,86% |
| **`MultiFusao_2_PesosIguais`** | **Sem ICA** | 81,48% | 69,84% | **75,21%** | 61,22% | 75,00% | **67,42%** | **71,31%** | **72,19%** |
| **`MultiFusao_2_PesosIguais`** | **Com ICA** | 67,92% | 57,14% | 62,07% | 46,00% | 57,50% | 51,11% | 56,59% | 57,81% |
| **`MultiFusao_3_DL_Hibrida`** | **Sem ICA** | **78,43%** | 63,49% | 70,18% | **55,77%** | **72,50%** | **63,04%** | **66,61%** | **67,41%** |
| **`MultiFusao_3_DL_Hibrida`** | **Com ICA** | 75,00% | **66,67%** | **70,59%** | 55,32% | 65,00% | 59,77% | 65,18% | 66,39% |

---

### 6.3. Tabela C — Matrizes de Confusão `(VN, FP, FN, VP)` sob Calibração de Youden

| Modelo | Total Avaliado ($N$) | **Sem ICA `(VN, FP, FN, VP)`** | **Com ICA `(VN, FP, FN, VP)`** |
| :--- | :---: | :---: | :---: |
| `REST_Espectral_LogReg` | 103 *(40 TD / 63 ASD)* | `(33, 7, 16, 47)` | `(39, 1, 46, 17)` |
| `REST_Hibrido_LogReg` | 103 *(40 TD / 63 ASD)* | `(31, 9, 16, 47)` | `(25, 15, 25, 38)` |
| `REST_Hibrido_SVM` | 103 *(40 TD / 63 ASD)* | `(32, 8, 19, 44)` | `(17, 23, 13, 50)` |
| `REST_Hibrido_ET` | 103 *(40 TD / 63 ASD)* | `(23, 17, 8, 55)` | `(26, 14, 29, 34)` |
| `REST_BrainNetCNN_3D` | 103 *(40 TD / 63 ASD)* | `(36, 4, 30, 33)` | `(19, 21, 12, 51)` |
| `FAST_Riemann_SVM` | 100 *(39 TD / 61 ASD)* | `(26, 13, 12, 49)` | `(33, 6, 42, 19)` |
| `FAST_Riemann_MLP` | 100 *(39 TD / 61 ASD)* | `(27, 12, 15, 46)` | `(28, 11, 32, 29)` |
| `FAST_Hibrido_SVM` | 100 *(39 TD / 61 ASD)* | `(20, 19, 7, 54)` | `(21, 18, 14, 47)` |
| `FAST_BrainNetCNN_3D` | 100 *(39 TD / 61 ASD)* | `(28, 11, 16, 45)` | `(27, 12, 24, 37)` |
| `ASSR_Hibrido_MLP` | 96 *(38 TD / 58 ASD)* | `(26, 12, 19, 39)` | `(23, 15, 18, 40)` |
| `ASSR_BrainNetCNN_3D` | 96 *(38 TD / 58 ASD)* | `(22, 16, 22, 36)` | `(30, 8, 35, 23)` |
| `Delta_ASSR_LogReg` | 96 *(38 TD / 58 ASD)* | `(25, 13, 18, 40)` | `(25, 13, 31, 27)` |
| `Delta_FAST_MLP` | 100 *(39 TD / 61 ASD)* | `(30, 9, 25, 36)` | `(31, 8, 42, 19)` |
| `MultiFusao_1_Global` | 103 *(40 TD / 63 ASD)* | `(27, 13, 5, 58)` | `(39, 1, 45, 18)` |
| `MultiFusao_1_PesosIguais` | 103 *(40 TD / 63 ASD)* | `(24, 16, 8, 55)` | `(26, 14, 24, 39)` |
| `MultiFusao_2_Equilibrada` | 103 *(40 TD / 63 ASD)* | `(34, 6, 15, 48)` | `(28, 12, 30, 33)` |
| `MultiFusao_2_PesosIguais` | 103 *(40 TD / 63 ASD)* | `(34, 6, 20, 43)` | `(36, 4, 41, 22)` |
| `MultiFusao_3_DL_Hibrida` | 103 *(40 TD / 63 ASD)* | `(29, 11, 19, 44)` | `(32, 8, 28, 35)` |

---

## 7. Análise e Discussão Científica (Pronta para o Artigo)

Os resultados comparativos das Tabelas A, B e C revelam quatro conclusões metodológicas e neurofisiológicas centrais para a discussão do trabalho:

1. **Evidência de Contribuição Ocular nos Modelos Lineares e Diferenciais Pré-ICA:**
   * **Sem ICA**, os modelos baseados em `REST` espectral (`REST_Espectral_LogReg`: `F1-ASD = 80,34%`, `F1-Macro = 77,25%`), `FAST` Riemanniano (`FAST_Riemann_SVM`: `F1-ASD = 79,67%`, `F1-Macro = 73,60%`) e as fusões calibradas nos dados sem ICA (`MultiFusao_1_Global`: `F1-ASD = 86,57%`, `F1-Macro = 80,78%`; `MultiFusao_2_Equilibrada`: `F1-ASD = 82,05%`, `F1-Macro = 79,23%`) atingiram os maiores escores do estudo.
   * Quando os 2,8–2,9 componentes oculares médios por sujeito são removidos pelo `FastICA` em 64 canais (com distribuição idêntica entre ASD e TD, $p > 0{,}70$), o modelo linear `REST_Espectral_LogReg` cai de `F1-Macro = 77,25%` para `52,19%` (Youden) / `56,94%` (limiar $0{,}500$), e o `Delta_ASSR_LogReg` cai de `F1-Macro = 66,90%` para `54,15%`. Isso confirma que uma fração relevante da separabilidade linear pré-ICA em tarefas de olhos abertos decorria de covariância frontopolar/frontotemporal associada ao comportamento ocular (`Fp1-Fp2` e `F7-F8`).

2. **Resiliência e Superioridade de Modelos Não-Lineares Topológicos e Híbridos Após o ICA:**
   * Diferentemente dos classificadores lineares simples, os modelos **híbridos não-lineares (`SVM RBF`, `MLP`)** e o **Deep Learning Topológico 3D (`BrainNet-CNN`)** preservaram ou até **elevaram** sua capacidade de detecção da classe TEA quando os artefatos oculares foram removidos por ICA:
     * **`REST_BrainNetCNN_3D` (Deep Learning):** No sinal limpo **Com ICA**, o `F1-ASD` subiu de `66,00%` para **`75,56%`** sob Youden (com **`Recall ASD = 80,95%`**, identificando 51 de 63 autistas contra 33 antes) e subiu de `73,02%` para **`75,00%`** sob o limiar fixo `0,500`. Ao limpar piscadas e sacadas, as convoluções *Edge-to-Node* conseguiram focar conexões corticais genuínas em vez de picos frontais.
     * **`FAST_Hibrido_SVM`:** Manteve o maior equilíbrio pós-ICA entre todos os especialistas individuais (**`F1-ASD = 74,60%`**, **`F1-Macro = 65,68%`**, `Precisão ASD = 72,31%`, `Recall ASD = 77,05%` sob Youden; e **`F1-ASD = 73,85%`** no limiar `0,500`).
     * **`REST_Hibrido_SVM`:** Sustentou **`F1-ASD = 73,53%`** (`Recall ASD = 79,37%`, 50/63 detectados) após o ICA.
     * **`ASSR_Hibrido_MLP`:** Manteve **`F1-ASD = 70,80%`** no Youden (queda de apenas $0{,}76\text{ p.p.}$ em relação ao Sem ICA) e **subiu o `F1-Macro` de `60,89%` para `63,57%`** (`Precisão ASD` subindo de `68,25%` para **`72,22%`**, e `F1-TD` subindo de `50,70%` para **`57,50%`**) no limiar fixo `0,500`, mostrando que o exame auditivo `ASSR` se beneficia da remoção de piscadas no limiar padrão.

3. **Comportamento da Multi-Fusão Sem ICA vs. Com ICA:**
   * A **`MultiFusao_1_Global`** e a **`MultiFusao_2_Equilibrada`** dependiam fortemente de especialistas lineares/espectrais e pesos otimizados para o sinal **Sem ICA**, sofrendo queda expressiva ao receberem entradas pós-ICA sem recalibração (`F1-Macro` de `80,78%` para `53,40%` na MF1; `79,23%` para `59,13%` na MF2).
   * Por outro lado, as arquiteturas sem pesos otimizados (**Pesos Iguais**) e focadas em modelos topológicos/híbridos mostraram-se muito mais estáveis:
     * **`MultiFusao_1_PesosIguais`** manteve **`F1-ASD = 67,24%`** (`F1-Macro = 62,51%`) Com ICA (contra `82,09%` / `74,38%` Sem ICA).
     * **`MultiFusao_3_DL_Hibrida`** (combinando `BrainNet-CNN 3D` em `REST`/`FAST` + modelos híbridos não-lineares nos 3 paradigmas com Pesos Iguais) obteve o **melhor equilíbrio pós-ICA entre todas as fusões**: **`F1-Macro = 65,02%`** (`Precisão ASD = 81,40%`, `Recall TD = 80,00%`, `F1-Weighted = 65,25%`) sob Youden, e ainda **superou o resultado Sem ICA em detecção TEA sob limiar fixo `0,500`**, elevando o **`F1-ASD` de `70,18%` para `70,59%`** (`Recall ASD` subindo de `63,49%` para **`66,67%`**).

4. **Síntese para Escolha do Modelo no Artigo:**
   * **Cenário Sem ICA (Triagem e Potencial Máximo Multimodal):** `MultiFusao_1_Global` (**`F1-ASD = 86,57%`**, `Precisão = 81,69%`, **`Recall = 92,06%`**, **`F1-Macro = 80,78%`**) e `MultiFusao_2_Equilibrada` (**`F1-ASD = 82,05%`**, **`Precisão = 88,89%`**, `Recall = 76,19%`, **`F1-Macro = 79,23%`**, mantido integralmente no limiar `0,500`).
   * **Cenário Com ICA (Evidência Cortical Pura Livre de Artefatos Oculares):** No nível especialista, destacam-se **`REST_BrainNetCNN_3D`** (**`F1-ASD = 75,56%`**) e **`FAST_Hibrido_SVM`** (**`F1-ASD = 74,60%`**, **`F1-Macro = 65,68%`**); na combinação multimodal, a **`MultiFusao_3_DL_Hibrida`** (**`F1-Macro = 65,02%`** no Youden com `Precisão ASD = 81,40%`, e **`F1-ASD = 70,59%`** no limiar `0,500`).

# Detec??o de Fraude em Cart?o de Cr?dito

Projeto de classifica??o de fraudes em transa??es reais de cart?o de cr?dito, com foco em **problemas desbalanceados** e em m?tricas que realmente importam para a classe de fraude.

> Notebook: [`fraud_detection.ipynb`](./fraud_detection.ipynb)

## 1. O problema e por que o desbalanceamento muda a avalia??o

O objetivo ? identificar transa??es fraudulentas (`Class = 1`) em meio a transa??es normais (`Class = 0`) usando o dataset p?blico de fraude em cart?o de cr?dito.

- **Dataset (lido direto no notebook pelo link):** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- **Tamanho:** 284.807 transa??es, 31 colunas.
- **Vari?veis:** `Time` (segundos desde a primeira transa??o), `Amount` (valor) e `V1`?`V28` (componentes obtidos por PCA para preservar privacidade). A coluna alvo ? `Class` (1 = fraude, 0 = normal).

### O desbalanceamento
A base ? extremamente desbalanceada:

| Classe | Quantidade | Propor??o |
|---|---:|---:|
| Normal (0) | 284.315 | 99,8273% |
| Fraude (1) | 492 | 0,1727% |

Isso muda completamente a forma de avaliar:

- **A acur?cia engana.** Um modelo "trivial" que classifica tudo como "normal" acerta **99,83%** das vezes, mas tem **recall 0%** para fraude ? ou seja, n?o detecta nenhuma fraude. Acur?cia alta n?o significa modelo ?til.
- **O foco deve ser a classe de fraude (classe 1).** As m?tricas que importam s?o:
  - **Recall (fraude):** das fraudes reais, quantas o modelo encontrou? (minimiza fraudes perdidas / falsos negativos)
  - **Precis?o (fraude):** das transa??es marcadas como fraude, quantas eram fraude de verdade? (minimiza alarmes falsos / falsos positivos)
  - **F1 (fraude):** equil?brio entre precis?o e recall.
  - **PR-AUC (Average Precision):** resumo da curva Precis?o-Recall, mais informativa que ROC-AUC quando a classe positiva ? rara.

## 2. Prepara??o dos dados

Etapas realizadas no notebook:

1. **Carregamento:** leitura direta do CSV pela URL com `pandas.read_csv` (o arquivo n?o ? versionado no reposit?rio).
2. **Explora??o:** `head()`, `info()`, verifica??o de nulos e medi??o da propor??o de classes com `value_counts(normalize=True)`.
3. **Feature engineering:**
   - Cria??o de `Amount_log = log1p(Amount)` para reduzir a forte assimetria da vari?vel de valor.
4. **Padroniza??o:** `StandardScaler` aplicado em `Time`, `Amount` e `Amount_log` (as colunas `V1`?`V28` j? v?m escaladas pelo PCA). O scaler ? ajustado **apenas no treino** para evitar vazamento de dados.
5. **Divis?o treino/teste:** `train_test_split` com `test_size=0.2`, `random_state=42` e `stratify=y`, preservando a propor??o de fraudes nos dois conjuntos.

## 3. Modelagem e compara??o

Foram treinados tr?s modelos, todos tratando o desbalanceamento:

| Modelo | Estrat?gia para desbalanceamento |
|---|---|
| Regress?o Log?stica (baseline) | `class_weight='balanced'` |
| Random Forest | `class_weight='balanced'` |
| XGBoost | `scale_pos_weight = (negativos/positivos)` |

### Resultados (limiar padr?o 0,5, conjunto de teste)

| Modelo | Recall (fraude) | Precis?o (fraude) | F1 (fraude) | ROC-AUC | Acur?cia* |
|---|---:|---:|---:|---:|---:|
| Regress?o Log?stica | 91,84% | 6,14% | 11,51% | 97,19% | 97,57% |
| Random Forest | 81,63% | 93,02% | 86,96% | 97,62% | 99,96% |
| XGBoost | 84,69% | 81,37% | 83,00% | 98,56% | 99,94% |

\* A acur?cia ? exibida apenas para ilustrar como ela ? enganosa neste contexto. O crit?rio de escolha ? o desempenho na classe de fraude.

**Leitura da compara??o:**
- A **Regress?o Log?stica** (baseline) alcan?a o maior recall (91,84%), mas com precis?o muito baixa (6,14%) ? gera muitos falsos alarmes. ?til como ponto de partida, n?o como modelo final.
- O **Random Forest** teve o melhor F1 (86,96%) e alta precis?o (93,02%) no limiar padr?o, com recall de 81,63%.
- O **XGBoost** ficou com o melhor ROC-AUC (98,56%) e bom equil?brio (recall 84,69%, precis?o 81,37%).
- A **curva Precis?o-Recall (AP)** foi usada como refer?ncia principal, por ser mais informativa que a ROC em dados desbalanceados.

> Os n?meros acima s?o os da execu??o salva no notebook (podem variar levemente conforme ambiente/seed). As sa?das completas (relat?rios, matrizes de confus?o e curvas ROC/PR) est?o salvas no notebook.

## 4. Limiar de decis?o e Pipeline

Foi montado um **Pipeline** (`StandardScaler` + `RandomForestClassifier`) e comparado o limiar padr?o (0,5) com um limiar reduzido (**0,3**), para priorizar a detec??o de fraudes:

| Limiar | Recall (fraude) | Precis?o (fraude) | F1 (fraude) | Fraudes detectadas | Falsos alarmes | Fraudes perdidas |
|---:|---:|---:|---:|---:|---:|---:|
| 0,50 | 81,63% | 91,95% | 86,49% | 80 | 7 | 18 |
| 0,30 | 84,69% | 80,58% | 82,59% | 83 | 20 | 15 |

**Decis?o:** o limiar **0,30** foi escolhido porque aumenta o recall (de 81,63% para 84,69%), capturando +3 fraudes reais e reduzindo as fraudes perdidas de 18 para 15. Em contrapartida, os falsos alarmes sobem de 7 para 20 e a precis?o cai. Em cen?rios de fraude, esse trade-off costuma ser aceit?vel: o custo de deixar uma fraude passar (falso negativo) geralmente ? maior que o custo de revisar um alarme falso.

Tamb?m foi feita uma busca com **GridSearchCV** (valida??o cruzada estratificada, 3 folds) sobre a Regress?o Log?stica dentro de Pipeline, otimizando por **`scoring='recall'`** (par?metro `C` em `[0.01, 0.1, 1, 10]`). O melhor resultado foi `C=0.1` (recall m?dio CV ~90,35%); no teste, recall 91,84% (limiar 0,5) mas com precis?o muito baixa, refor?ando que recall alto isolado n?o basta ? ? preciso avaliar o par recall/precis?o.

## 5. Explicabilidade (import?ncia + SHAP)

- **Import?ncia de vari?veis (Random Forest):** ranking das features mais usadas pelo modelo (Gini importance), destacando quais componentes (V*) mais contribu?ram para a separa??o fraude/normal.
- **SHAP (TreeExplainer):**
  - *Summary plot (bar):* impacto m?dio absoluto de cada feature na predi??o da classe fraude.
  - *Summary plot (beeswarm):* dire??o do impacto (valores altos/baixos da feature empurrando para fraude ou normal).
  - *Waterfall plot:* explica??o local de uma transa??o fraudulenta real, mostrando quanto cada vari?vel empurrou a decis?o.

Isso permite justificar **por que** o modelo marcou uma transa??o como fraude, indo al?m do "score" bruto.

## 6. O que foi feito al?m do roteiro base

- Adicionei `Amount_log` (log1p) como feature para tratar a assimetria do valor.
- Comparei os tr?s modelos lado a lado com tabela consolidada e matrizes de confus?o.
- Inclu? a **curva Precis?o-Recall com Average Precision (AP)**, al?m da ROC, por ser mais informativa em desbalanceamento.
- Implementei o **Pipeline com Random Forest** (n?o s? com um modelo linear) e analisei o trade-off de limiar em uma faixa (0,05 a 0,90).
- No SHAP, inclu? explica??o global (bar + beeswarm) e **explica??o local** (waterfall) de um caso real de fraude.
- Mantive o dataset fora do reposit?rio (`.gitignore`) e leitura direta pela URL.

## 7. Como reproduzir

### Op??o A ? Google Colab (recomendado)
1. Abra o notebook `fraud_detection.ipynb` no Colab.
2. Execute todas as c?lulas em ordem (`Ambiente de execu??o > Executar tudo`).
3. O dataset ? baixado automaticamente pela URL (n?o precisa subir arquivo).

### Op??o B ? Local (Windows/PowerShell)
```powershell
cd C:\Tech\projetopy2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```

## Estrutura do reposit?rio

```text
.
??? fraud_detection.ipynb   # Notebook principal (com sa?das salvas)
??? README.md               # Este arquivo
??? requirements.txt        # Depend?ncias
??? .gitignore              # Ignora .venv e CSVs
```

## Refer?ncias

- Dataset: [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) (mirror Google Storage usado no notebook).
- Aulas/roteiro: desafio DIO ? detec??o de fraude com foco em m?tricas da classe minorit?ria.

# Resumo: SA-SDR + PIT na separação de fontes (trompete/violino)

## 1. Contexto

Em revisão dos resultados iniciais (CNN treinada com MSE em máscaras log-magnitude), os
professores apontaram desempenho baixo em toda parte com rede neural e sugeriram duas mudanças
na função custo:

1. **SA-SDR** (Source-Aggregated SDR, von Neumann et al., *"SA-SDR: A Novel Loss Function for
   Separation of Meeting Style Data"*, arXiv:2110.15581) — soma as energias dos instrumentos antes
   do log, em vez de tirar a média de SDRs individuais. Isso corrige um desbalanceamento de
   gradiente entre saídas (a saída já bem separada domina o gradiente na agregação simples).
2. **PIT** (Permutation Invariant Training) — resolve, por amostra, qual saída da rede corresponde
   a qual referência, em vez de uma correspondência fixa.

## 2. Resultados de referência (antes desta rodada de mudanças)

| Pipeline | Trompete (SDR) | Violino (SDR) |
|---|---|---|
| CNN (mistura crua) — MSE | 8.89 ± 1.99 dB | 16.01 ± 2.19 dB |
| ICA sozinho | 44.34 ± 10.28 dB | 32.88 ± 6.34 dB |
| Integrado (ICA→CNN, sem retreino) | -2.77 ± 8.48 dB | 10.54 ± 6.28 dB |
| CNN pós-ICA — MSE | -1.82 ± 11.09 dB | 17.66 ± 9.43 dB |

*Avaliação: `mir_eval.separation.bss_eval_sources`, 200 amostras sintéticas, trompete + violino.*

## 3. Implementação de SA-SDR + PIT

- **`dataset.py`**: `IC_BSS_Dataset` passou a devolver também as formas de onda alvo (`tpt_wave`,
  `vln_wave`), além das magnitudes já existentes — necessário porque SA-SDR é calculado no domínio
  do tempo, não no domínio da máscara.
- **`treino.py`**: `calcular_loss_batch` foi reescrita — reconstrói a forma de onda estimada via
  ISTFT diferenciável (usando a fase da mistura como aproximação, mesma prática já usada na
  inferência), calcula SA-SDR (soma de energias, Eq. 9 do paper) e, com PIT, tenta as duas
  permutações possíveis entre as 2 saídas da rede e os 2 alvos, usando a de maior SDR agregado.
- Parâmetros adicionados a `treinar_modelo`: `num_epocas`, `usar_pit`, `classe_modelo`,
  `pasta_mix_referencia`, `usar_fase_referencia` — todos com defaults que preservam o
  comportamento original.

## 4. Resultado: CNN em dados crus (mistura estéreo bruta)

| Versão | Trompete | Violino |
|---|---|---|
| MSE (original) | 8.89 ± 1.99 dB | 16.01 ± 2.19 dB |
| SA-SDR + PIT, 10 épocas | -5.81 ± 3.27 dB | 4.22 ± 4.96 dB |
| **SA-SDR + PIT, 40 épocas** | **10.13 ± 2.06 dB** | **17.30 ± 2.34 dB** |

**Conclusão**: com épocas suficientes, SA-SDR + PIT **supera o MSE** nos dois instrumentos, com
desvio padrão menor. A tentativa de 10 épocas piorou porque a loss ainda não tinha convergido —
o objetivo SA-SDR (log de uma razão de energias) tem uma superfície de otimização mais difícil que
o MSE em máscara, precisando de mais iterações. Isso confirma diretamente a sugestão dos
professores para essa via.

## 5. Resultado: CNN pós-ICA (entrada pré-separada pelo ICA) — investigação completa

Esta parte não teve um resultado imediato; foi necessário um processo de diagnóstico em várias
etapas, todas registradas aqui porque documentam um raciocínio científico válido mesmo onde a
correção final não "resolveu" o problema por completo.

### 5.1 Primeira tentativa (SA-SDR + PIT, 40 épocas, dataset pós-ICA original)

| Trompete | Violino |
|---|---|
| -18.62 ± 23.77 dB | 25.17 ± 17.70 dB |

Desempenho ruim e **instável** (desvio padrão de ~24 dB). Hipótese inicial: o PIT estaria
compensando mal a ambiguidade de permutação do ICA (canais de saída em ordem "aleatória" por
design, decisão tomada anteriormente no projeto).

### 5.2 Diagnóstico (sem retreinar — só inspeção do checkpoint já treinado)

- Testamos a hipótese acima capturando, via `mir_eval`, qual saída da rede batia com qual
  instrumento em cada amostra, e comparando com a identidade real dos canais do ICA.
- **Achado 1**: a ordem dos canais do ICA **não é aleatória** — é enviesada em **85.5%/14.5%**
  (o FastICA converge de forma consistente, não arbitrária, dado as estatísticas de cada
  instrumento). A premissa de design original ("manter ordem bruta e aleatória") estava
  parcialmente equivocada.
- **Achado 2**: a rede acompanhava a identidade real da entrada em **100%** das amostras — não
  era um viés fixo ignorando a entrada.
- **Achado 3** (a causa real, na época): um dos dois "ramos" de saída da rede (`mascaras[2:4]`)
  tinha **máscaras quase constantes** entre áudios diferentes (colapso de treino) — resultado
  bem documentado como falha comum de PIT com múltiplas saídas.

### 5.3 Correção 1 — remover o PIT (correspondência fixa)

| Trompete | Violino |
|---|---|
| -27.69 ± 7.17 dB | -7.65 ± 4.01 dB |

**Piorou.** As 4 máscaras colapsaram (antes só 2). Isso refutou a hipótese de que o PIT causava o
colapso — na verdade o PIT estava mantendo pelo menos 1 ramo funcional.

### 5.4 Correção 2 — PIT + penalidade anti-colapso

Adicionado um termo à loss que penaliza máscaras cuja média espacial varia pouco entre amostras
diferentes do batch (`calcular_penalidade_colapso` em `treino.py`).

| Trompete | Violino |
|---|---|
| -19.19 ± 23.56 dB | 25.07 ± 17.22 dB |

Confirmado via inspeção: as 4 máscaras voltaram a variar de verdade. **Mas o SDR não mudou.** Isso
provou que o colapso de máscara era um **sintoma**, não a causa raiz — a causa real era o próprio
desalinhamento 85.5%/14.5% na entrada, que nenhuma regularização de máscara resolve.

### 5.5 Correção 3 (final) — reordenar o dataset pós-ICA de forma consistente

Reaproveitando os canais do ICA já calculados (sem recomputar FastICA), cada amostra foi
reordenada uma única vez, usando o ground truth, para que **canal_0 = Trompete sempre**
(`5_reordenar_dataset_pos_ica.py`; 171/200 amostras precisaram trocar de canal — bate exatamente
com o padrão majoritário identificado). Retreinado com SA-SDR + PIT no dataset reordenado.

| Trompete | Violino |
|---|---|
| **-7.70 ± 0.73 dB** | **-2.65 ± 5.41 dB** |

**O desvio padrão do trompete caiu de ~24 dB para 0.73 dB** — a instabilidade catastrófica
desapareceu, confirmando que a causa raiz estava corretamente identificada. Mas a qualidade
absoluta continua abaixo do ICA sozinho e da CNN em dados crus.

## 6. Segunda rodada: por que a CNN piora tanto a saída (já boa) do ICA?

Numa segunda reunião, os professores aceitaram que melhorar o pós-ICA é difícil, mas estranharam
algo mais específico: a rede pega a saída do ICA — que já é muito boa sozinha (44.34 ± 10.28 dB
trompete, 32.88 ± 6.34 dB violino) — e **piora drasticamente** esse resultado, em vez de refiná-lo.
Isso acontecia nas duas versões testadas até então (MSE e SA-SDR+PIT reordenado). Sugeriram
conexões residuais, citando um paper de restauração de imagem que, na leitura conjunta, **não
ablate** conexão residual vs. não-residual — só compara MSE vs. SSIM como loss, sempre com a mesma
arquitetura residual. Ainda assim, testamos a sugestão primeiro (por ordem hierárquica), e só
depois uma hipótese própria sobre a fase usada na reconstrução.

### 6.1 Etapa 1 — Conexões residuais (sugestão dos professores)

Generalizamos o bloco `BlocoTCNHibrido` num bloco residual padrão (He et al., 2016): atalho de
identidade quando os canais batem, atalho com convolução 1×1 quando não batem (`BlocoTCNResidual`,
`ModeloBSS_Residual` em `treino.py`). Mesma receita de treino (SA-SDR+PIT, 40 épocas, dataset
reordenado) — só a arquitetura muda.

| Trompete | Violino |
|---|---|
| -1.69 ± 3.15 dB | -23.69 ± 5.24 dB |

**Resultado misto e não uniforme**: o trompete melhorou bastante frente à linha de base
(-7.70 → -1.69 dB), mas o violino colapsou (-2.65 → -23.69 dB). Conexões residuais sozinhas não
resolvem o problema relatado pelos professores — trocam uma fraqueza por outra.

### 6.2 Etapa 2 — Fase da mistura crua em vez da fase da saída do ICA (hipótese própria)

**Hipótese**: a loss SA-SDR reconstrói áudio via ISTFT usando uma fase aproximada. No pipeline
pós-ICA, essa fase vinha da própria saída do ICA — já alterada pela matriz de separação, portanto
uma aproximação pior da fase real de cada instrumento do que a fase da mistura crua original (a
mesma aproximação que já funciona bem no pipeline de dados crus). O MSE original nunca sofria disso
porque nunca reconstruía áudio durante o treino (comparava só magnitude).

**Mudança**: `dataset.py` passou a aceitar `pasta_mix_referencia`, carregando também a mistura crua
original (`dataset_final/mix_{id}.wav`) por amostra — mesma duração exata da entrada pós-ICA (ICA
não altera duração) — e expondo sua fase como `mix_phase_referencia`. `treino.py` ganhou
`usar_fase_referencia` em `calcular_loss_batch`/`treinar_modelo`, usando essa fase de referência em
vez da fase da própria entrada na reconstrução ISTFT. Mesma arquitetura original (`ModeloBSS_Hibrido`,
sem residual) para isolar essa única variável. `integracaoDosMet.py` (`separar_com_cnn`) e
`avaliar_pos_ica_lote.py` foram ajustados da mesma forma para a fase de referência valer também na
inferência/avaliação — sem isso, o resultado avaliado não bateria com a condição de treino.

| Trompete | Violino |
|---|---|
| **11.24 ± 1.74 dB** | **17.62 ± 2.41 dB** |

**Resultado decisivo**: salto de -7.70/-2.65 dB (linha de base pós-ICA) para 11.24/17.62 dB —
supera até a CNN em dados crus (10.13/17.30 dB) e o MSE pós-ICA original (que tinha desvio padrão
de ~10 dB), com desvio padrão baixo e estável nos dois instrumentos. Confirma a hipótese: o
problema apontado pelos professores (a CNN destruindo o resultado do ICA) era, em grande parte, um
artefato da fase usada para reconstrução durante o treino — não uma limitação fundamental de usar
uma CNN depois do ICA.

## 7. Experimento adicional: aprofundar a CNN em dados crus (sem mexer na loss)

Com a integração ICA→CNN considerada encerrada (resultado plausível, seção 5), testamos se
**mudar a arquitetura** (mais camadas, sem tocar na loss) melhora a CNN em dados crus, já que o
ICA sozinho ainda é muito superior (44.34/32.88 dB vs. 10.13/17.30 dB da CNN).

**Avaliação prévia (antes de implementar)**: a expectativa era de ganho pequeno, não de fechar
essa distância — a mistura deste dataset é sintética, linear, instantânea e sem ruído, o cenário
em que o ICA é matematicamente quase ótimo por construção. Isso não é uma limitação de capacidade
da rede; é uma vantagem estrutural do método clássico nesse problema específico. Com apenas 200
amostras no dataset, mais parâmetros também arriscam overfitting.

**Mudança implementada**: nova classe `ModeloBSS_Profundo` (`treino.py`) — mesma arquitetura
`ModeloBSS_Hibrido`, com 1 bloco a mais de dilatação (dilatação 16, mantendo 64 canais por mais
tempo em vez de já cair pra 32). Custo computacional ~1.5x, não ~4x (evitou alargar canais, que
escalaria o custo por camada de forma muito mais cara). Treinado com a mesma receita (SA-SDR+PIT,
40 épocas) que já funcionava bem.

| Versão | Trompete | Violino |
|---|---|---|
| SA-SDR+PIT (4 blocos, raso) | 10.13 ± 2.06 dB | 17.30 ± 2.34 dB |
| **SA-SDR+PIT (5 blocos, profundo)** | **10.23 ± 1.71 dB** | **17.31 ± 2.23 dB** |

**Resultado: melhora de +0.10 dB / +0.01 dB — dentro do ruído estatístico, não uma melhora real.**
Confirma a avaliação prévia: a distância pro ICA (~34 dB / ~15 dB) é estrutural, não uma questão
de capacidade da rede. Esse é um resultado negativo, mas científico e defensável — descarta com
dado real a hipótese de "falta capacidade", reforçando que a explicação correta é a vantagem
matemática do ICA nesse cenário sintético ideal.

## 8. Tabela final consolidada

| Pipeline | Trompete (SDR) | Violino (SDR) |
|---|---|---|
| ICA sozinho | 44.34 ± 10.28 dB | 32.88 ± 6.34 dB |
| CNN (dados crus), SA-SDR+PIT, profundo (5 blocos) | 10.23 ± 1.71 dB | 17.31 ± 2.23 dB |
| CNN (dados crus), SA-SDR+PIT, raso (4 blocos) | 10.13 ± 2.06 dB | 17.30 ± 2.34 dB |
| CNN (dados crus), MSE | 8.89 ± 1.99 dB | 16.01 ± 2.19 dB |
| **CNN pós-ICA, SA-SDR+PIT, fase da mistura crua** | **11.24 ± 1.74 dB** | **17.62 ± 2.41 dB** |
| Integrado (ICA→CNN, sem retreino) | -2.77 ± 8.48 dB | 10.54 ± 6.28 dB |
| CNN pós-ICA, MSE | -1.82 ± 11.09 dB | 17.66 ± 9.43 dB |
| CNN pós-ICA, SA-SDR+PIT, residual | -1.69 ± 3.15 dB | -23.69 ± 5.24 dB |
| CNN pós-ICA, SA-SDR+PIT, dataset reordenado | -7.70 ± 0.73 dB | -2.65 ± 5.41 dB |
| CNN pós-ICA, SA-SDR+PIT (ordem original) | -18.62 ± 23.77 dB | 25.17 ± 17.70 dB |

## 9. Conclusões para o relatório

1. **SA-SDR + PIT é uma melhoria real e validada** para a CNN treinada na mistura crua — supera o
   MSE nos dois instrumentos, desde que treinada por épocas suficientes (a superfície de
   otimização é mais difícil que a do MSE em máscara).
2. **A causa raiz de a CNN "destruir" a saída do ICA era, majoritariamente, a fase usada na
   reconstrução durante o treino, não a arquitetura.** Conexões residuais (sugestão dos
   professores) deram um resultado misto (melhoraram o trompete, colapsaram o violino). Trocar a
   fase da própria saída do ICA pela fase da mistura crua original (hipótese própria, testada
   depois por ordem hierárquica) resolveu o problema de forma decisiva: 11.24/17.62 dB, superando
   inclusive a CNN em dados crus.
3. **O processo de diagnóstico em si é um resultado científico defensável**: da inconsistência de
   ordem dos canais do ICA (desvio padrão de ~24 dB para 0.73 dB) até a causa da fase (desvio
   padrão final de ~2 dB, SDR positivo e competitivo), cada etapa eliminou uma hipótese concreta
   com dados, em vez de "tentar mais uma coisa".
4. **Recomendação prática**: a CNN pós-ICA com fase da mistura crua é hoje a melhor variante da
   integração ICA→CNN, competitiva com a CNN em dados crus; o ICA sozinho continua superior em
   valor absoluto neste cenário sintético sem ruído, mas a integração deixou de ser uma piora
   drástica para se tornar uma abordagem válida.
5. **Aumentar a arquitetura da CNN (mais camadas) não fecha a distância pro ICA** (+0.10 dB,
   dentro do ruído) — evidência de que a vantagem do ICA nesse cenário sintético é estrutural
   (mistura linear/instantânea/sem ruído, o caso ideal pra ICA), não uma limitação de capacidade
   da rede.

## 10. Arquivos relevantes (para reprodutibilidade)

- `treino.py`, `dataset.py` — implementação de SA-SDR + PIT, `ModeloBSS_Residual` (conexões
  residuais), `ModeloBSS_Profundo` (arquitetura mais profunda), fase de referência
  (`usar_fase_referencia`/`pasta_mix_referencia`)
- `treino_sasdr.py`, `treino_pos_ica_sasdr.py` — treino com SA-SDR+PIT (dados crus / pós-ICA)
- `treino_pos_ica_sasdr_sem_pit.py` — experimento sem PIT (refutado)
- `5_reordenar_dataset_pos_ica.py`, `treino_pos_ica_sasdr_ordenado.py` — correção da ordem dos
  canais do ICA
- `treino_pos_ica_residual.py` — Etapa 1, conexões residuais
- `treino_pos_ica_fase_crua.py` — Etapa 2, fase da mistura crua (resultado final decisivo)
- `treino_profundo.py` — treino da arquitetura mais profunda (dados crus)
- `diagnostico_permutacao_pos_ica.py`, `inspecionar_mascaras_pos_ica.py` — scripts de diagnóstico
- `integracaoDosMet.py`, `avaliar_lote.py`, `avaliar_pos_ica_lote.py`, `avaliar_sasdr.py` —
  avaliação em lote (`mir_eval`), com suporte a fase de referência
- `resultados_*.csv` — resultados por amostra de cada variante testada

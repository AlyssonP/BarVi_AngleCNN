# AngleCNN-BarVi

## Visão Geral

O **AngleCNN-BarVi** é um projeto de pesquisa e desenvolvimento que propõe um **pipeline híbrido para decodificação de códigos de barras**, combinando **detecção baseada em deep learning** com **refinamento angular via rede neural convolucional (CNN)**, visando aumentar a taxa de sucesso na leitura de códigos de barras em cenários industriais.

O pipeline é composto por **duas etapas principais**:

1. **Localização do código de barras** na imagem (detecção);
2. **Refinamento angular** da região detectada, seguido da **decodificação do código de barras**.

Essa abordagem busca melhorar a robustez da leitura em casos onde os códigos estão inclinados ou mal alinhados, cenário comum na **Indústria 4.0**.

---

## Base de Dados

Para treinamento e testes do pipeline, é utilizado o **dataset BarBeR**:

* Dataset: [https://ditto.ing.unimore.it/barber/](https://ditto.ing.unimore.it/barber/)
* Repositório oficial: [https://github.com/Henvezz95/BarBeR.git](https://github.com/Henvezz95/BarBeR.git)

Neste projeto, existe uma pasta dedicada `./BarBeR` que contém **scripts adaptados do repositório original**, utilizados principalmente para:

* Geração de anotações no formato **COCO**;
* Conversão de anotações **COCO → YOLO**.

### Geração de anotações COCO

```bash
python3 ./BarBeR/python/generate_coco_annotations.py \
    -c ./BarBeR/config/generate_coco_annotations_config.yaml \
    -k 0
```

### Conversão de anotações COCO para YOLO

```bash
python3 ./BarBeR/python/convert_coco_to_yolo.py \
    -c ./BarBeR_Dataset/Annotations/COCO/ \
    -o "./datasets/00_dataset/"
```

Após baixar o dataset BarBeR completo e integrá-lo ao projeto, é possível seguir os passos acima. Para mais detalhes sobre o funcionamento interno desses scripts, consulte o repositório oficial do BarBeR.

---

## Instalação

Crie e ative um ambiente virtual:

```bash
virtualenv venv
source venv/bin/activate
```

Instale as dependências:

```bash
pip install -r ./requeriments.txt
```

---

## Treinamento do Modelo AngleCNN

Para o treinamento do **AngleCNN**, foi necessário criar um **dataset sintético de códigos de barras rotacionados**. O processo seguiu os passos abaixo:

1. Seleção de imagens do BarBeR contendo códigos de barras **aproximadamente horizontais (ângulo ≈ 0°)**;
2. Utilização dessas imagens para gerar versões rotacionadas em **ângulos aleatórios**;
3. Criação de um dataset sintético rotulado para regressão de ângulo.

O dataset sintético gerado está disponível em:

* [https://drive.google.com/drive/folders/1fbPr8srGUQ6qH0DaqVGfV4cxTlrbmug7?usp=sharing](https://drive.google.com/drive/folders/1fbPr8srGUQ6qH0DaqVGfV4cxTlrbmug7?usp=sharing)

### Etapas de preparação do dataset sintético

Copiar os labels das imagens selecionadas do BarBeR:

```bash
python3 ./utils/copyLabels.py
```

Gerar arquivo `.txt` contendo os caminhos das imagens selecionadas:

```bash
python3 ./utils/generatePathIMG.py
```

Gerar o dataset sintético com rotações aleatórias:

```bash
python3 ./utils/generateDataset.py
```

### Treinamento

Após a criação do dataset sintético, o treinamento do modelo AngleCNN é realizado com o comando:

```bash
python3 trainAngleCNN.py
```

* O treinamento inicial é realizado por **100 épocas**;
* Ao final, o modelo é **exportado no formato ONNX**;
* O modelo treinado é salvo na pasta `./models`.

---

## Teste do Pipeline

Para a etapa de testes, foi utilizado um modelo **YOLOv8 Nano**, treinado a partir das configurações do BarBeR e armazenado na pasta `./models`.

O script de teste executa **dois cenários experimentais**:

1. **Pipeline base**: apenas localização do código e decodificação direta;
2. **Pipeline proposto**: localização → refinamento angular → decodificação.

Os testes foram realizados com aproximadamente **30 imagens** separadas do dataset BarBeR.

### Execução dos testes

```bash
python3 ./TestScenarios.py
```

Como saída, serão gerados os arquivos:

* `methods00.json` – resultados sem refinamento angular;
* `methods01.json` – resultados com refinamento angular.

---

## Análise dos Resultados

Após a execução dos testes experimentais:

1. Copie os arquivos `.json` gerados para a pasta:

   ```
   ./analise/dados/
   ```

2. Execute o notebook de análise:

   ```
   ./analise/analise_V0.ipynb
   ```

O notebook realiza a comparação quantitativa entre os métodos, permitindo avaliar o impacto do refinamento angular na taxa de decodificação.

---

## Conclusão

Este projeto encontra-se **em desenvolvimento contínuo**. O objetivo principal é alcançar um **equilíbrio entre baixo tempo de processamento e alta eficácia na decodificação de códigos de barras**, com foco em aplicações da **Indústria 4.0**.

### Trabalhos Futuros

* Avaliação do pipeline em **dispositivos de borda**;
* Testes em **ambientes industriais reais**;
* Otimizações adicionais de desempenho e robustez;
* Expansão do pipeline para diferentes padrões de códigos de barras.

---

## Licença

Este projeto é utilizado para fins acadêmicos e de pesquisa.

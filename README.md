# Comparador Planet x Sentinel

Projeto independente para comparar uma mascara Planet de alta resolucao com uma mascara Sentinel-2 georreferenciada.

## Metricas

- percentual positivo em cada fonte;
- diferenca em pontos percentuais;
- matriz de confusao;
- concordancia;
- precisao e revocacao;
- F1;
- Intersection over Union (IoU).

A imagem Planet e agregada para a grade Sentinel antes da comparacao. Isso evita inflar artificialmente o numero de observacoes pela maior resolucao espacial da Planet.

## Instalacao

```powershell
python -m pip install -r requirements.txt
```

## Mascara Planet revisada

Este e o modo recomendado:

```powershell
python compare_planet_sentinel.py `
  --planet-mask "dados\mascara_planet.tif" `
  --sentinel-mask "dados\sentinel_exposed_mask_bsi_008.tif" `
  --output "resultados\metricas.json" `
  --output-fraction "resultados\fracao_planet_na_grade_sentinel.tif"
```

## Planet multibanda por NDVI

Para uma triagem preliminar com PlanetScope Analytic de quatro bandas:

```powershell
python compare_planet_sentinel.py `
  --planet-image "dados\planet_analytic.tif" `
  --red-band 3 `
  --nir-band 4 `
  --ndvi-threshold 0.28 `
  --sentinel-mask "dados\sentinel_exposed_mask_bsi_008.tif" `
  --output "resultados\metricas-preliminares.json"
```

Esse modo identifica baixa cobertura vegetal, nao solo exposto confirmado. PlanetScope sem SWIR nao reproduz o BSI Sentinel-2 e pode confundir pastagem seca com solo.

## Entradas

Os dois arquivos devem ser GeoTIFFs com CRS e georreferenciamento. A mascara usa `0` para classe negativa e qualquer valor positivo para classe positiva. Pixels `nodata` nao entram nas metricas.

## Testes

```powershell
python -m unittest discover -s tests -v
```

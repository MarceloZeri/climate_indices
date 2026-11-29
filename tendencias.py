# Programa para calcular as tendênicas de SPI12, CDD, CWD e R50mm desde 1961 até 2023, usando os dados do Xavier.
import xarray as xr
import numpy as np

# Patch para compatibilidade com o NumPy 2.0 (o alias np.NaN foi removido)
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import regionmask
import pymannkendall as mk
import os

mundo = '/Users/marcelozeri/Library/CloudStorage/OneDrive-Pessoal/Dados/IIS/Mapas/Longitude_Graticules_and_World_Countries_Boundaries-shp/bordas.shp'
estados = '/Users/marcelozeri/Library/CloudStorage/OneDrive-Pessoal/Dados/IIS/Mapas/estadosl_2007.shp'
biomas_shp='/Users/marcelozeri/Library/CloudStorage/GoogleDrive-marcelozeri@gmail.com/Meu Drive/Biblioteca/mapas/Biomas_250mil/lm_bioma_250.shp'
input_path = '/Users/marcelozeri/Library/CloudStorage/GoogleDrive-marcelozeri@gmail.com/Meu Drive/Dados/'
output_path = '/Users/marcelozeri/Documents/Python/PhilTrans/'

# Caminhos dos arquivos de saída
spi12_file = f'{input_path}SPI12_Xavier_BR.nc'
cdd_file = f'{input_path}cdd_annual_Xavier.nc'
cwd_file = f'{input_path}cwd_annual_Xavier.nc'
r50_file = f'{input_path}r50_annual_Xavier.nc'

def pettitt_test(data):
    """Implementação do teste de mudança de tendência de Pettitt."""
    data = np.asarray(data)
    n = len(data)
    if n < 2: return None, 1.0
    
    # Postos da série
    ranks = pd.Series(data).rank()
    u = np.zeros(n)
    for k in range(1, n + 1):
        u[k-1] = 2 * np.sum(ranks[:k]) - k * (n + 1)
    
    k_at_max = np.argmax(np.abs(u))
    u_max = np.abs(u[k_at_max])
    # p-value aproximado
    p_value = 2 * np.exp((-6 * u_max**2) / (n**3 + n**2))
    return k_at_max, p_value

if __name__ == '__main__':
    # 1. Carregar dados e homogeneizar (média anual para SPI12)
    print("Carregando e processando dados...")
    ds_spi = xr.open_dataset(spi12_file).resample(time='YS').mean().rename({'spi12': 'SPI12'})
    ds_cdd = xr.open_dataset(cdd_file).rename({'pr': 'CDD'})
    ds_cwd = xr.open_dataset(cwd_file).rename({'pr': 'CWD'})
    ds_r50 = xr.open_dataset(r50_file).rename({'r50': 'R50mm'})
    
    # Combinar todas as métricas em um único dataset
    ds_all = xr.merge([ds_spi, ds_cdd, ds_cwd, ds_r50])

    # Limitar os dados até o final de 2023, excluindo o ano de 2024
    ds_all = ds_all.sel(time=slice(None, '2023'))

    # 2. Preparar Máscara de Biomas
    gdf_biomas = gpd.read_file(biomas_shp)
    biomas_mask = regionmask.mask_3D_geopandas(gdf_biomas, ds_all.lon, ds_all.lat)

    # 3. Calcular Médias por Bioma
    print("Calculando médias espaciais por bioma...")
    weights = np.cos(np.deg2rad(ds_all.lat))
    
    biome_series = []
    for i in range(len(gdf_biomas)):
        name = gdf_biomas.iloc[i]['Bioma']
        print(f"Processando: {name}")
        mask = biomas_mask.sel(region=i)
        # Cálculo direto na memória
        series = ds_all.where(mask).weighted(weights).mean(dim=['lat', 'lon'])
        series.coords['biome'] = name
        biome_series.append(series)
    
    # Concatenar os resultados
    ds_biomes = xr.concat(biome_series, dim='biome')
    print("Cálculos concluídos.")

    # 4. Teste de Mann-Kendall e tabela de tendências por bioma e métrica
    significance_level = 0.05
    metrics = ['SPI12', 'CDD', 'CWD', 'R50mm']
    trend_results = {}
    trend_rows = []

    for biome_name in ds_biomes.biome.values:
        for metric in metrics:
            data_series = ds_biomes[metric].sel(biome=biome_name).values
            mk_res = mk.original_test(data_series)
            trend_results[(biome_name, metric)] = mk_res

            if mk_res.Tau > 0:
                trend = 'Crescente'
            elif mk_res.Tau < 0:
                trend = 'Decrescente'
            else:
                trend = 'Sem tendência'

            significant = mk_res.p < significance_level
            trend_rows.append({
                'Bioma': biome_name,
                'Métrica': metric,
                'Tendência': f'{trend}*' if significant else trend,
                'Inclinação de Sen (unidade/ano)': mk_res.slope,
                'Tau de Kendall': mk_res.Tau,
                'p-valor': mk_res.p,
                'Significativa (p < 0,05)': 'Sim' if significant else 'Não',
            })

    trend_table = pd.DataFrame(trend_rows)
    trend_table_path = os.path.join(output_path, 'tendencias_por_bioma_metrica.txt')
    trend_table.to_csv(
        trend_table_path,
        sep='\t',
        index=False,
        float_format='%.6g',
        encoding='utf-8',
    )
    with open(trend_table_path, 'a', encoding='utf-8') as table_file:
        table_file.write(
            '\n* Tendência estatisticamente significativa pelo teste de '
            'Mann-Kendall (p < 0,05).\n'
        )
    print(f"Tabela de tendências salva em: {trend_table_path}")

    # 5. Gráficos e Teste de Pettitt
    print("Gerando gráficos...")
    vars_to_plot = ['CDD', 'CWD', 'R50mm']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # FIGURA 1: CDD, CWD, R50mm
    fig1, axes1 = plt.subplots(nrows=3, ncols=1, figsize=(12, 12), sharex=True)
    years = ds_biomes.time.dt.year.values

    for idx, var in enumerate(vars_to_plot):
        ax = axes1[idx]
        for i, biome_name in enumerate(ds_biomes.biome.values):
            biome_color = colors[i % len(colors)]
            data_series = ds_biomes[var].sel(biome=biome_name).values
            
            mk_res = trend_results[(biome_name, var)]
            lw = 3.0 if mk_res.p < significance_level else 1.5

            # Plot da série temporal
            ax.plot(years, data_series, label=biome_name, color=biome_color, linewidth=lw)
            
            # Teste de Pettitt
            cp_idx, p_val = pettitt_test(data_series)
            if p_val < 0.05: # Apenas se for significativo
                break_year = years[cp_idx]
                ax.axvline(x=break_year, color=biome_color, linestyle=':', alpha=0.4)
                
                # Médias antes e depois da quebra
                mean_pre = np.mean(data_series[:cp_idx+1])
                mean_pos = np.mean(data_series[cp_idx+1:])
                ax.hlines(y=mean_pre, xmin=years[0], xmax=break_year, color=biome_color, linestyle='--', linewidth=1.2, alpha=0.8)
                ax.hlines(y=mean_pos, xmin=break_year, xmax=years[-1], color=biome_color, linestyle='--', linewidth=1.2, alpha=0.8)
        
        ax.set_ylabel(var, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc='upper left', bbox_to_anchor=(1, 1), title="Biomes")

    axes1[-1].set_xlabel('Year', fontsize=12)
    #fig1.suptitle('Indicadores de Extremos por Bioma (1961-2023)\nLinhas grossas indicam tendência significativa (Mann-Kendall, p<0.05)', 
    #              fontsize=14, fontweight='bold')
    fig1.tight_layout(rect=[0, 0.03, 0.85, 0.95])
    fig1.savefig(f'{output_path}tendencias_extremos.png', dpi=300, bbox_inches='tight')

    # FIGURA 2: SPI12 (Um bioma por painel, 3x2)
    fig_spi, axes_spi = plt.subplots(nrows=3, ncols=2, figsize=(15, 12), sharex=True, sharey=True)
    axes_spi = axes_spi.flatten()

    for i, biome_name in enumerate(ds_biomes.biome.values):
        ax = axes_spi[i]
        data_series = ds_biomes['SPI12'].sel(biome=biome_name).values
        
        mk_res = trend_results[(biome_name, 'SPI12')]
        lw = 2.5 if mk_res.p < significance_level else 1.2

        # Plot da série temporal
        ax.plot(years, data_series, color=colors[i % len(colors)], label=biome_name, linewidth=lw)
        
        # Teste de Pettitt e Médias
        cp_idx, p_val = pettitt_test(data_series)
        if p_val < 0.05:
            break_year = years[cp_idx]
            ax.axvline(x=break_year, color='black', linestyle=':', alpha=0.7)
            
            # Médias antes e depois
            mean_pre = np.mean(data_series[:cp_idx+1])
            mean_pos = np.mean(data_series[cp_idx+1:])
            
            ax.hlines(y=mean_pre, xmin=years[0], xmax=break_year, color='black', linestyle='--', linewidth=2)
            ax.hlines(y=mean_pos, xmin=break_year, xmax=years[-1], color='red', linestyle='--', linewidth=2)
            
            #ax.set_title(f"{biome_name} (Quebra em {break_year})", fontsize=11, fontweight='bold')
            ax.set_title(f"{biome_name}", fontsize=11, fontweight='bold')
        else:
            ax.set_title(f"{biome_name}", fontsize=11, fontweight='bold')

        ax.axhline(0, color='gray', linewidth=0.8, alpha=0.5) # Linha de neutralidade do SPI
        ax.grid(True, alpha=0.2)

        # Adicionar rótulos apenas nas bordas externas (coluna 0 e linha 2)
        if i % 2 == 0:
            ax.set_ylabel('SPI12', fontsize=12, fontweight='bold')
        if i >= 4:
            ax.set_xlabel('Year', fontsize=12, fontweight='bold')

    # Esconder subplots vazios caso haja menos de 6 biomas
    for j in range(i + 1, len(axes_spi)):
        axes_spi[j].axis('off')

    #fig_spi.suptitle('Análise de Quebra de Tendência - SPI12 (1961-2023)\nLinhas grossas: tendência significativa (MK p<0.05). Horizontais: médias pré/pós quebra (Pettitt p<0.05)', 
    #                 fontsize=14, fontweight='bold')
    
    fig_spi.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_spi = f'{output_path}tendencias_spi12_biomas.png'
    fig_spi.savefig(save_spi, dpi=300, bbox_inches='tight')
    
    print(f"Gráficos salvos em:\n1. {output_path}tendencias_extremos.png\n2. {save_spi}")

    plt.show()

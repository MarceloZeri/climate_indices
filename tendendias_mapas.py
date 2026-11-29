# Programa para calcular e plotar tendências em grade para SPI12, CDD, CWD e R50mm.
import xarray as xr
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pymannkendall as mk
import os
import regionmask

# Patch para compatibilidade com o NumPy 2.0 (o alias np.NaN foi removido)
if not hasattr(np, "NaN"):
    np.NaN = np.nan

# --- Paths (do contexto) ---
mundo = '/Users/marcelozeri/Library/CloudStorage/OneDrive-Pessoal/Dados/IIS/Mapas/Longitude_Graticules_and_World_Countries_Boundaries-shp/bordas.shp'
estados = '/Users/marcelozeri/Library/CloudStorage/OneDrive-Pessoal/Dados/IIS/Mapas/estadosl_2007.shp'
biomas_shp='/Users/marcelozeri/Library/CloudStorage/OneDrive-Pessoal/Trabalho/mapas/Biomas_250mil/lm_bioma_250.shp'
spi12_path = '/Users/marcelozeri/Documents/Python/PhilTrans/SPI12_Xavier_BR.nc'
output_path = '/Users/marcelozeri/Documents/Python/PhilTrans/'

cdd_file = f'{output_path}cdd_annual_Xavier.nc'
cwd_file = f'{output_path}cwd_annual_Xavier.nc'
r50_file = f'{output_path}r50_annual_Xavier.nc'

def mk_test_wrapper(data):
    """
    Função wrapper para aplicar o teste de Mann-Kendall a um array 1D do numpy.
    Retorna o slope e o p-value. Lida com NaNs e dados insuficientes.
    """
    if np.all(np.isnan(data)):
        return np.nan, np.nan
    
    valid_data = data[~np.isnan(data)]
    if len(valid_data) < 3: # Mann-Kendall precisa de pelo menos 3 pontos para um teste significativo
        return np.nan, np.nan
    
    try:
        res = mk.original_test(valid_data)
        return res.slope, res.p
    except Exception: # Captura potenciais erros do pymannkendall em casos extremos
        return np.nan, np.nan

if __name__ == '__main__':
    # Processamento paralelo removido. Os dados serão carregados diretamente na memória.

    # 1. Carregar e preparar dados
    print("Carregando e processando dados...")
    
    # Carregamos os dados sem chunks para processamento sequencial na memória
    ds_spi = xr.open_dataset(spi12_path)
    spi12_annual = ds_spi['spi12'].resample(time='YS').mean(dim='time').rename('SPI12')
    
    # Outras métricas já são anuais
    cdd_annual = xr.open_dataset(cdd_file)['pr'].rename('CDD')
    cwd_annual = xr.open_dataset(cwd_file)['pr'].rename('CWD')
    r50_annual = xr.open_dataset(r50_file)['r50'].rename('R50mm')

    # Garantir que todos os datasets tenham intervalos de tempo e coordenadas consistentes
    # Encontrar o intervalo de tempo comum (ex: 1961-2023)
    start_year = max(spi12_annual.time.dt.year.min().item(), 
                     cdd_annual.time.dt.year.min().item(),
                     cwd_annual.time.dt.year.min().item(),
                     r50_annual.time.dt.year.min().item())
    end_year = min(spi12_annual.time.dt.year.max().item(), 
                   cdd_annual.time.dt.year.max().item(),
                   cwd_annual.time.dt.year.max().item(),
                   r50_annual.time.dt.year.max().item())
    
    # Selecionar o recorte de tempo comum
    spi12_annual = spi12_annual.sel(time=slice(str(start_year), str(end_year)))
    cdd_annual = cdd_annual.sel(time=slice(str(start_year), str(end_year)))
    cwd_annual = cwd_annual.sel(time=slice(str(start_year), str(end_year)))
    r50_annual = r50_annual.sel(time=slice(str(start_year), str(end_year)))

    # Combinar em um único Dataset para facilitar a iteração
    ds_all_annual = xr.Dataset({
        'SPI12': spi12_annual,
        'CDD': cdd_annual,
        'CWD': cwd_annual,
        'R50mm': r50_annual
    })

    # Recortar CDD, CWD e R50mm para os contornos do Brasil
    gdf_estados = gpd.read_file(estados)
    mask = regionmask.mask_geopandas(gdf_estados, ds_all_annual.lon, ds_all_annual.lat)
    
    for var in ['CDD', 'CWD', 'R50mm']:
        ds_all_annual[var] = ds_all_annual[var].where(mask.notnull())

    # 2. Calcular tendências Mann-Kendall para cada pixel
    print("Calculando tendências Mann-Kendall (slope e p-value) para cada pixel...")
    trend_results = {}
    for var_name in ds_all_annual.data_vars:
        print(f"Processando variável: {var_name}")
        # Aplicar o teste de Mann-Kendall usando xarray.apply_ufunc
        mk_slopes, mk_p_values = xr.apply_ufunc(
            mk_test_wrapper,
            ds_all_annual[var_name],
            input_core_dims=[['time']],
            output_core_dims=[[], []], # slope e p-value são saídas escalares por célula de grade
            vectorize=True, # Aplica a função elemento a elemento sobre as dimensões não-core (lat, lon)            
            output_dtypes=[ds_all_annual[var_name].dtype, ds_all_annual[var_name].dtype],
        )
        # Como os dados já estão na memória, o resultado é um array NumPy direto
        trend_results[var_name] = {'slope': mk_slopes, 'p_value': mk_p_values}

    print("Cálculo de tendências concluído.")

    # 3. Configurar Gráfico
    print("Gerando mapas de tendência...")
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(16, 12), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten() # Achatar para facilitar a iteração
    labels_abc = ['A', 'B', 'C', 'D']

    # Carregar shapefiles para plotagem
    gdf_estados = gpd.read_file(estados)
    gdf_biomas = gpd.read_file(biomas_shp)
    gdf_mundo = gpd.read_file(mundo)

    # Otimização: Converter shapefiles para features do Cartopy uma única vez
    estados_feature = cfeature.ShapelyFeature(gdf_estados.geometry, ccrs.PlateCarree(),
                                            facecolor='none', edgecolor='black', linewidth=0.5)
    mundo_feature = cfeature.ShapelyFeature(gdf_mundo.geometry, ccrs.PlateCarree(),
                                            facecolor='none', edgecolor='#444444', linewidth=0.4)

    vars_to_plot = ['SPI12', 'CDD', 'CWD', 'R50mm']
    cmaps = {
        'SPI12': 'RdBu', # Divergente para SPI (positivo/negativo)
        'CDD': 'RdBu_r', # Divergente: azul (negativo) para vermelho (positivo)
        'CWD': 'YlGnBu', # Sequencial para aumento de dias úmidos
        'R50mm': 'Blues' # Sequencial para aumento de dias de chuva forte
    }
    # Definir vmin/vmax para melhor visualização, ajuste conforme necessário
    vlims = {
        'SPI12': (-0.05, 0.05), # Exemplo: -0.05 a 0.05 unidades de SPI por ano
        'CDD': (-0.5, 0.5),     # Exemplo: -0.5 a 0.5 dias por ano
        'CWD': (-0.5, 0.5),     # Exemplo: -0.5 a 0.5 dias por ano
        'R50mm': (-0.1, 0.1)    # Exemplo: -0.1 a 0.1 dias por ano
    }

    for i, var_name in enumerate(vars_to_plot):
        ax = axes[i]
        slope_data = trend_results[var_name]['slope']
        p_value_data = trend_results[var_name]['p_value']
        
        # Plotar o slope
        im = slope_data.plot(ax=ax, transform=ccrs.PlateCarree(), 
                             add_colorbar=False, cmap=cmaps[var_name],
                             vmin=vlims[var_name][0], vmax=vlims[var_name][1])
        
        # Adicionar shapefiles
        ax.add_feature(estados_feature)
        ax.add_feature(mundo_feature)
        
        # Configurações de layout
        ax.set_extent([-75, -34, -34, 6], crs=ccrs.PlateCarree()) # Extensão para o Brasil
        ax.coastlines(resolution='10m', linewidth=0.8)
        ax.set_title('') # Títulos removidos conforme solicitado
        
        # Adicionar letras A, B, C, D
        ax.text(0.02, 0.98, labels_abc[i], transform=ax.transAxes, fontsize=18, fontweight='bold', va='top')
        
        # Remover labels de lat/lon para manter o gráfico limpo
        ax.set_xlabel('')
        ax.set_ylabel('')

        # Adicionar colorbar individual
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
        cbar.set_label(f'Trend ({var_name}/year)', fontsize=10)

        # Plotar hachuras para regiões significativas (p < 0.05)
        significant_mask = p_value_data < 0.05

        # Criar grades 2D para lon e lat para contourf
        lon_grid, lat_grid = np.meshgrid(slope_data.lon.values, slope_data.lat.values)
        
        # Plotar hachuras apenas onde significant_mask é True
        ax.contourf(
            lon_grid, lat_grid, significant_mask.values,
            levels=[0.5, 1.5], # Hachura onde a máscara é True (1)
            colors='none', # Sem cor de preenchimento
            hatches=['///'], # Padrão de hachura
            transform=ccrs.PlateCarree(),
            add_colorbar=False,
            zorder=2 # Garante que as hachuras fiquem sobre os dados, mas abaixo das bordas
        )
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.98]) # Ajusta o layout para evitar sobreposição do título
    save_name = f'{output_path}tendencias_mapas_Xavier.png'
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"Figura salva em: {save_name}")
    
    plt.show()
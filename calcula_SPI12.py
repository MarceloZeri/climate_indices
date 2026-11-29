# Programa usado para calcular o SPI-12 a partir dos netCDF da base do Xavier
import xarray as xr
import xclim.indices as xci
import numpy as np
from dask.distributed import Client

# Patch para compatibilidade com o NumPy 2.0 (o alias np.NaN foi removido)
if not hasattr(np, "NaN"):
    np.NaN = np.nan

if __name__ == '__main__':
    # 0. Inicializa o cliente Dask para usar os 14 cores
    # n_workers=14 cria processos separados, superando o limite do GIL do Python
    client = Client(n_workers=14, threads_per_worker=1, memory_limit='2GB')
    print(f"Dask Dashboard disponível em: {client.dashboard_link}")

    dados = [
        '/Volumes/KINGSTON/Dados/Xavier/pr_19610101_19801231_BR-DWGD_UFES_UTEXAS_v_3.2.3.nc',
        '/Volumes/KINGSTON/Dados/Xavier/pr_19810101_20001231_BR-DWGD_UFES_UTEXAS_v_3.2.3.nc',
        '/Volumes/KINGSTON/Dados/Xavier/pr_20010101_20240320_BR-DWGD_UFES_UTEXAS_v_3.2.3.nc']

    # 1. Carregar e concatenar os arquivos NetCDF com chunks iniciais
    ds = xr.open_mfdataset(dados, combine='by_coords', chunks={'time': 365, 'latitude': 100, 'longitude': 100}, parallel=True)

    # 2. Renomear as dimensões
    ds = ds.rename({'latitude': 'lat', 'longitude': 'lon'})

    # 3. Resample dos dados diários para totais mensais
    pr_monthly = ds['pr'].resample(time='1MS').sum(min_count=1)

    # 4. Ajustar Chunks e Unidades para Processamento Paralelo Espacial
    # Mantemos a série temporal inteira (-1) mas dividimos lat e lon para distribuir entre os 14 cores.
    # Chunks de ~50x50 são bons para a grade do Xavier no Brasil.
    pr_monthly = pr_monthly.chunk({'time': -1, 'lat': 50, 'lon': 50})

    # O xclim exige unidades de taxa/fluxo
    pr_monthly.attrs['units'] = 'mm/d'

    # 5. Calcular o SPI usando xclim
    spi12 = xci.standardized_precipitation_index(
        pr_monthly,
        window=12,
        dist="gamma",
        freq="MS"
    )

    # 6. Criar o dataset final e salvar em disco
    ds_spi = spi12.to_dataset(name='spi12')
    output_file = '/Users/marcelozeri/Documents/Python/PhilTrans/SPI12_Xavier_BR.nc'
    
    # O salvamento disparará o processamento paralelo
    ds_spi.to_netcdf(output_file)
    
    client.close()
    print(f"Cálculo concluído. Arquivo salvo em: {output_file}")

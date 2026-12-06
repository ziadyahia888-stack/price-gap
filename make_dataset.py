"""Generates a SYNTHETIC Egyptian flat-listings dataset (same schema as real listings sites).
Replace data/egypt_flats.csv with a real scraped/Kaggle file that has the same columns to retrain."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
N = 3000
# EGP per m2 (rough 2025-26 market tiers)
districts = {"Zamalek":120000,"New Cairo":55000,"Maadi":58000,"Sheikh Zayed":50000,"Heliopolis":48000,
             "Nasr City":36000,"6th October":28000,"Shorouk":26000,"Giza":30000,"Obour":22000}
d = rng.choice(list(districts), N, p=[.04,.20,.10,.12,.08,.14,.12,.07,.08,.05])
ppm = np.array([districts[x] for x in d])
area = np.clip(rng.normal(150,55,N),50,400).round()
bedrooms = np.clip((area/55 + rng.normal(0,.5,N)).round(),1,6).astype(int)
bathrooms = np.clip((bedrooms*.6 + rng.normal(0,.5,N)).round(),1,5).astype(int)
age = np.clip(rng.exponential(9,N),0,45).round()
floor = rng.integers(0,15,N)
finishing = rng.choice(["Unfinished","Semi-finished","Fully-finished"],N,p=[.25,.35,.40])
fin_f = pd.Series(finishing).map({"Unfinished":.82,"Semi-finished":.93,"Fully-finished":1.08}).values
price = (area**1.04)*ppm*fin_f*np.exp(-0.018*age)*(1+0.012*bathrooms)*(1+0.004*np.minimum(floor,8)) \
        * np.exp(rng.normal(0,0.12,N))
df = pd.DataFrame(dict(area=area,bedrooms=bedrooms,bathrooms=bathrooms,age=age,floor=floor,
                       finishing=finishing,district=d,price=price.round(-3)))
df.loc[rng.choice(N,int(.06*N),replace=False),"age"] = np.nan      # missing values
df.loc[rng.choice(N,int(.03*N),replace=False),"floor"] = np.nan
df.to_csv("data/egypt_flats.csv",index=False); print(df.shape); print(df.head())

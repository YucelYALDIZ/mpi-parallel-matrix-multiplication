import random

N = 1024  

for dosya_adi in ['a.txt', 'b.txt']:
    with open(dosya_adi, 'w') as f:
        f.write(f"{N}\n")  # İlk satıra matris boyutu
        for i in range(N):
            satir = [str(random.randint(1, 10)) for _ in range(N)]
            f.write(" ".join(satir) + "\n")
            
print("a.txt ve b.txt dosyalari basariyla olusturuldu!")
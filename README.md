# PSD-B

## Menjalankan dokumentasi MyST

Pastikan Node.js 22 atau lebih baru sudah terpasang. Dari direktori root repository:

```powershell
# Build situs HTML
npx --yes mystmd build --html

# Jalankan server preview lokal
npx --yes mystmd start
```

Buka URL lokal yang dicetak oleh perintah `start`.
Jika ingin menggunakan perintah `myst` secara langsung, instal CLI sekali:

```powershell
npm install --global mystmd
myst start
```
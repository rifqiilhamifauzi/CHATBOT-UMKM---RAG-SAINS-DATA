"""Modul tool (Function Calling) untuk perhitungan bisnis UMKM: HPP, BEP, laba, margin, dan simulasi harga jual."""

import math
from typing import Any, Literal

from langchain_core.tools import tool


def _round_num(value: float, digits: int = 2) -> float:
    """Membulatkan angka desimal agar rapi dibaca LLM dan pengguna."""
    return round(float(value), digits)


def _error_result(pesan: str) -> dict[str, Any]:
    """Membuat payload error terstruktur untuk dikembalikan ke model."""
    return {"status": "error", "pesan": pesan}


@tool
def hitung_hpp(
    biaya_bahan_baku: float = 0.0,
    biaya_tenaga_kerja_langsung: float = 0.0,
    biaya_kemasan: float = 0.0,
    biaya_overhead_produksi: float = 0.0,
    jumlah_unit: int = 1,
    persediaan_awal: float = 0.0,
    pembelian_bersih: float = 0.0,
    persediaan_akhir: float = 0.0,
    metode: Literal["produksi", "dagang"] = "produksi",
) -> dict[str, Any]:
    """Menghitung Harga Pokok Produksi / Penjualan (HPP) total dan per unit.

    Gunakan tool ini saat pengguna ingin menghitung HPP usaha produksi/kuliner
    (dari biaya bahan baku, tenaga kerja langsung, kemasan, dan overhead produksi)
    atau HPP usaha dagang (persediaan awal + pembelian bersih - persediaan akhir).
    """
    if jumlah_unit < 1:
        return _error_result("Jumlah unit harus minimal 1.")

    numeric_inputs = [
        biaya_bahan_baku,
        biaya_tenaga_kerja_langsung,
        biaya_kemasan,
        biaya_overhead_produksi,
        persediaan_awal,
        pembelian_bersih,
        persediaan_akhir,
    ]
    if any(val < 0 for val in numeric_inputs):
        return _error_result("Seluruh komponen biaya dan persediaan tidak boleh bernilai negatif.")

    biaya_produksi_total = (
        biaya_bahan_baku
        + biaya_tenaga_kerja_langsung
        + biaya_kemasan
        + biaya_overhead_produksi
    )

    # Deteksi otomatis metode dagang jika user mengisi komponen persediaan tanpa biaya produksi
    gunakan_dagang = metode == "dagang" or (
        biaya_produksi_total == 0 and (persediaan_awal > 0 or pembelian_bersih > 0)
    )

    if gunakan_dagang:
        barang_tersedia = persediaan_awal + pembelian_bersih
        if persediaan_akhir > barang_tersedia:
            return _error_result(
                "Persediaan akhir tidak boleh lebih besar dari total persediaan awal + pembelian bersih."
            )
        total_hpp = barang_tersedia - persediaan_akhir
        hpp_per_unit = total_hpp / jumlah_unit
        return {
            "status": "ok",
            "metode": "dagang",
            "jumlah_unit": jumlah_unit,
            "total_hpp": _round_num(total_hpp),
            "hpp_per_unit": _round_num(hpp_per_unit),
            "rincian": {
                "persediaan_awal": _round_num(persediaan_awal),
                "pembelian_bersih": _round_num(pembelian_bersih),
                "barang_tersedia_untuk_dijual": _round_num(barang_tersedia),
                "persediaan_akhir": _round_num(persediaan_akhir),
            },
        }

    hpp_per_unit = biaya_produksi_total / jumlah_unit
    return {
        "status": "ok",
        "metode": "produksi",
        "jumlah_unit": jumlah_unit,
        "total_hpp": _round_num(biaya_produksi_total),
        "hpp_per_unit": _round_num(hpp_per_unit),
        "rincian": {
            "biaya_bahan_baku": _round_num(biaya_bahan_baku),
            "biaya_tenaga_kerja_langsung": _round_num(biaya_tenaga_kerja_langsung),
            "biaya_kemasan": _round_num(biaya_kemasan),
            "biaya_overhead_produksi": _round_num(biaya_overhead_produksi),
        },
    }


@tool
def hitung_bep(
    biaya_tetap: float,
    harga_jual_per_unit: float,
    biaya_variabel_per_unit: float,
    target_laba: float = 0.0,
) -> dict[str, Any]:
    """Menghitung Break-Even Point (BEP / titik impas) dalam unit dan rupiah, serta target penjualan untuk laba tertentu.

    Gunakan tool ini saat pengguna menanyakan titik impas (BEP), berapa unit minimal yang harus terjual
    agar balik modal, atau berapa penjualan yang dibutuhkan untuk mencapai target laba tertentu.
    """
    if biaya_tetap < 0 or biaya_variabel_per_unit < 0 or target_laba < 0:
        return _error_result("Biaya tetap, biaya variabel, dan target laba tidak boleh negatif.")
    if harga_jual_per_unit <= 0:
        return _error_result("Harga jual per unit harus lebih besar dari 0.")

    margin_kontribusi = harga_jual_per_unit - biaya_variabel_per_unit
    if margin_kontribusi <= 0:
        return _error_result(
            "Harga jual per unit harus lebih besar dari biaya variabel/HPP per unit "
            "karena margin kontribusi saat ini <= 0 sehingga titik impas tidak dapat tercapai."
        )

    rasio_margin_kontribusi = margin_kontribusi / harga_jual_per_unit
    bep_unit_eksak = biaya_tetap / margin_kontribusi
    bep_unit_bulat = math.ceil(bep_unit_eksak)
    bep_rupiah = biaya_tetap / rasio_margin_kontribusi

    result: dict[str, Any] = {
        "status": "ok",
        "input": {
            "biaya_tetap": _round_num(biaya_tetap),
            "harga_jual_per_unit": _round_num(harga_jual_per_unit),
            "biaya_variabel_per_unit": _round_num(biaya_variabel_per_unit),
        },
        "margin_kontribusi_per_unit": _round_num(margin_kontribusi),
        "rasio_margin_kontribusi_persen": _round_num(rasio_margin_kontribusi * 100),
        "bep_unit_eksak": _round_num(bep_unit_eksak),
        "bep_unit_pembulatan_atas": bep_unit_bulat,
        "bep_omzet_rupiah": _round_num(bep_rupiah),
    }

    if target_laba > 0:
        unit_target_eksak = (biaya_tetap + target_laba) / margin_kontribusi
        result["target_laba"] = {
            "target_laba_rupiah": _round_num(target_laba),
            "unit_eksak": _round_num(unit_target_eksak),
            "unit_pembulatan_atas": math.ceil(unit_target_eksak),
            "omzet_dibutuhkan_rupiah": _round_num(unit_target_eksak * harga_jual_per_unit),
        }

    return result


@tool
def hitung_keuntungan_dan_margin(
    harga_jual_per_unit: float,
    hpp_per_unit: float,
    jumlah_terjual: int = 1,
    biaya_operasional_tetap: float = 0.0,
    diskon_persen: float = 0.0,
) -> dict[str, Any]:
    """Menghitung omzet, laba kotor, laba bersih operasional, persentase margin (gross & net), dan markup.

    Gunakan tool ini saat pengguna menanyakan keuntungan/profit, persentase margin, markup,
    atau dampak pemberian diskon terhadap laba usaha.
    """
    if harga_jual_per_unit <= 0:
        return _error_result("Harga jual per unit harus lebih besar dari 0.")
    if hpp_per_unit < 0 or biaya_operasional_tetap < 0:
        return _error_result("HPP dan biaya operasional tetap tidak boleh negatif.")
    if jumlah_terjual < 1:
        return _error_result("Jumlah unit terjual harus minimal 1.")
    if not 0 <= diskon_persen <= 100:
        return _error_result("Diskon persen harus berada di antara 0 dan 100.")

    harga_efektif = harga_jual_per_unit * (1.0 - diskon_persen / 100.0)
    omzet_kotor = harga_jual_per_unit * jumlah_terjual
    total_diskon = (harga_jual_per_unit - harga_efektif) * jumlah_terjual
    omzet_bersih = harga_efektif * jumlah_terjual
    total_hpp = hpp_per_unit * jumlah_terjual

    laba_kotor = omzet_bersih - total_hpp
    laba_kotor_per_unit = harga_efektif - hpp_per_unit
    laba_bersih = laba_kotor - biaya_operasional_tetap

    gross_margin = (laba_kotor / omzet_bersih * 100.0) if omzet_bersih > 0 else 0.0
    net_margin = (laba_bersih / omzet_bersih * 100.0) if omzet_bersih > 0 else 0.0
    markup = ((harga_efektif - hpp_per_unit) / hpp_per_unit * 100.0) if hpp_per_unit > 0 else None

    if laba_bersih > 0:
        status_laba = "Untung"
    elif laba_bersih == 0:
        status_laba = "Impas"
    else:
        status_laba = "Rugi"

    return {
        "status": "ok",
        "jumlah_terjual": jumlah_terjual,
        "harga_jual_normal_per_unit": _round_num(harga_jual_per_unit),
        "diskon_persen": _round_num(diskon_persen),
        "harga_jual_efektif_per_unit": _round_num(harga_efektif),
        "hpp_per_unit": _round_num(hpp_per_unit),
        "omzet_kotor": _round_num(omzet_kotor),
        "total_diskon": _round_num(total_diskon),
        "omzet_bersih": _round_num(omzet_bersih),
        "total_hpp": _round_num(total_hpp),
        "laba_kotor": _round_num(laba_kotor),
        "laba_kotor_per_unit": _round_num(laba_kotor_per_unit),
        "biaya_operasional_tetap": _round_num(biaya_operasional_tetap),
        "laba_bersih_operasional": _round_num(laba_bersih),
        "gross_margin_persen": _round_num(gross_margin),
        "net_margin_persen": _round_num(net_margin),
        "markup_dari_hpp_persen": _round_num(markup) if markup is not None else None,
        "status_keuangan": status_laba,
    }


@tool
def simulasi_harga_jual(
    hpp_per_unit: float,
    biaya_tetap: float = 0.0,
    estimasi_penjualan_unit: int = 100,
    daftar_harga_uji: list[float] | None = None,
    daftar_margin_persen: list[float] | None = None,
    diskon_persen: float = 0.0,
) -> dict[str, Any]:
    """Mensimulasikan beberapa skenario harga jual produk beserta margin, markup, estimasi laba, dan BEP.

    Gunakan tool ini saat pengguna ingin menentukan atau membandingkan beberapa opsi harga jual,
    baik berdasarkan daftar harga tertentu (daftar_harga_uji) maupun berdasarkan target margin
    keuntungan (daftar_margin_persen).
    """
    if hpp_per_unit < 0 or biaya_tetap < 0:
        return _error_result("HPP per unit dan biaya tetap tidak boleh negatif.")
    if estimasi_penjualan_unit < 1:
        return _error_result("Estimasi penjualan unit harus minimal 1.")
    if not 0 <= diskon_persen < 100:
        return _error_result("Diskon persen harus berada di antara 0 dan kurang dari 100.")

    alokasi_biaya_tetap_per_unit = biaya_tetap / estimasi_penjualan_unit
    biaya_penuh_per_unit = hpp_per_unit + alokasi_biaya_tetap_per_unit

    kandidat_skenario: list[tuple[str, float]] = []

    if daftar_harga_uji:
        for harga in daftar_harga_uji:
            if harga <= 0:
                return _error_result("Setiap harga pada daftar_harga_uji harus lebih besar dari 0.")
            kandidat_skenario.append((f"Harga uji Rp{int(round(harga)):,}".replace(",", "."), float(harga)))
    else:
        if hpp_per_unit <= 0:
            return _error_result(
                "Untuk simulasi otomatis berdasarkan target margin, hpp_per_unit harus > 0 "
                "(atau berikan daftar_harga_uji secara eksplisit)."
            )
        target_margins = daftar_margin_persen if daftar_margin_persen else [20.0, 30.0, 40.0, 50.0]
        for margin in target_margins:
            if not 0 < margin < 100:
                return _error_result("Setiap target margin persen harus di antara 0 dan 100 (eksklusif).")
            harga_sebelum_diskon = hpp_per_unit / (1.0 - margin / 100.0)
            if diskon_persen > 0:
                harga_sebelum_diskon = harga_sebelum_diskon / (1.0 - diskon_persen / 100.0)
            kandidat_skenario.append((f"Target margin {margin:g}%", harga_sebelum_diskon))

    hasil_skenario = []
    for label, harga_jual in kandidat_skenario:
        harga_efektif = harga_jual * (1.0 - diskon_persen / 100.0)
        laba_kotor_per_unit = harga_efektif - hpp_per_unit
        gross_margin = (laba_kotor_per_unit / harga_efektif * 100.0) if harga_efektif > 0 else 0.0
        markup = ((harga_efektif - hpp_per_unit) / hpp_per_unit * 100.0) if hpp_per_unit > 0 else None

        estimasi_omzet = harga_efektif * estimasi_penjualan_unit
        estimasi_laba_kotor = laba_kotor_per_unit * estimasi_penjualan_unit
        estimasi_laba_bersih = estimasi_laba_kotor - biaya_tetap
        net_margin = (estimasi_laba_bersih / estimasi_omzet * 100.0) if estimasi_omzet > 0 else 0.0

        if biaya_tetap == 0:
            bep_unit = 0 if laba_kotor_per_unit > 0 else None
        elif laba_kotor_per_unit > 0:
            bep_unit = math.ceil(biaya_tetap / laba_kotor_per_unit)
        else:
            bep_unit = None

        hasil_skenario.append({
            "skenario": label,
            "harga_jual_normal": _round_num(harga_jual),
            "harga_jual_efektif_setelah_diskon": _round_num(harga_efektif),
            "laba_kotor_per_unit": _round_num(laba_kotor_per_unit),
            "gross_margin_persen": _round_num(gross_margin),
            "markup_dari_hpp_persen": _round_num(markup) if markup is not None else None,
            "estimasi_omzet": _round_num(estimasi_omzet),
            "estimasi_laba_kotor": _round_num(estimasi_laba_kotor),
            "estimasi_laba_bersih": _round_num(estimasi_laba_bersih),
            "net_margin_persen": _round_num(net_margin),
            "bep_unit": bep_unit,
            "menutup_biaya_penuh": harga_efektif >= biaya_penuh_per_unit,
        })

    return {
        "status": "ok",
        "ringkasan_biaya": {
            "hpp_per_unit": _round_num(hpp_per_unit),
            "biaya_tetap": _round_num(biaya_tetap),
            "estimasi_penjualan_unit": estimasi_penjualan_unit,
            "alokasi_biaya_tetap_per_unit": _round_num(alokasi_biaya_tetap_per_unit),
            "biaya_penuh_minimum_per_unit": _round_num(biaya_penuh_per_unit),
            "diskon_persen": _round_num(diskon_persen),
        },
        "skenario": hasil_skenario,
    }


UMKM_FINANCE_TOOLS = [
    hitung_hpp,
    hitung_bep,
    hitung_keuntungan_dan_margin,
    simulasi_harga_jual,
]

TOOL_MAP = {tool_fn.name: tool_fn for tool_fn in UMKM_FINANCE_TOOLS}

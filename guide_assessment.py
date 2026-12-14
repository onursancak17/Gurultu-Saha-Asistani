"""Bakanlık 2011 kılavuzu, s.47 ve EK-V s.77–84. Ölçüm verisini değiştirmez."""
from math import isfinite, log10
from decimal import Decimal

BANDS = (20,25,31.5,40,50,63,80,100,125,160,200,250,315,400,500,630,
         800,1000,1250,1600,2000,2500,3150,4000,5000,6300,8000,10000,12500)

def valid(value):
    try:
        return value is not None and isfinite(float(value))
    except (TypeError, ValueError):
        return False

def tonal_threshold(hz):
    if 25 <= hz <= 125:
        return 15
    if 160 <= hz <= 400:
        return 8
    if 500 <= hz <= 10000:
        return 5
    return None

def tonal_analysis(levels):
    """A ağırlıklı 1/3 oktav Leq, merkez bant ve iki doğrudan komşusu."""
    rows = []
    for i in range(1, len(BANDS)-1):
        left, hz, right = BANDS[i-1:i+2]
        threshold = tonal_threshold(hz)
        if threshold is None:
            continue
        a, b, c = (levels.get(f) for f in (left,hz,right))
        dl = dr = None
        if not all(map(valid, (a,b,c))):
            status = "Eksik / ölçüm alt sınırı"
        else:
            dl = Decimal(str(b)) - Decimal(str(a))
            dr = Decimal(str(b)) - Decimal(str(c))
            if dl > threshold and dr > threshold:
                status = "Tonal"
            elif min(dl,dr) == threshold:
                status = "Eşik — uzman kontrolü"
            else:
                status = "Tonal değil"
        rows.append({"Hz": hz, "Sol Hz": left, "Sağ Hz": right,
                     "Sol Leq": a, "Merkez Leq": b, "Sağ Leq": c,
                     "Sol fark dB": float(dl) if dl is not None else None,
                     "Sağ fark dB": float(dr) if dr is not None else None,
                     "Eşik dB": threshold, "Sonuç": status})
    return rows

def tonal_correction(rows):
    if any(r["Sonuç"] == "Tonal" for r in rows):
        return 6.0
    if all(r["Sonuç"] == "Tonal değil" for r in rows):
        return 0.0
    return None

def pure_source(total, background):
    if not valid(total) or not valid(background):
        return None
    delta = float(total)-float(background)
    if delta < 3-1e-9:
        return None
    if delta >= 10-1e-9:
        return float(total)
    return float(total) + 10*log10(1-10**(-delta/10))

def impulse_correction(imax, fmax):
    if not valid(imax) or not valid(fmax):
        return None
    return min(5.0, max(0.0, float(imax)-float(fmax)-2.0))

def low_frequency_correction(laeq, lceq, audible=None):
    if not valid(laeq) or not valid(lceq):
        return None
    delta = Decimal(str(lceq))-Decimal(str(laeq))
    if delta <= 15:
        return 0.0
    if audible is None:
        return None
    return 5.0 if audible else 0.0

def energy_mean(levels, durations=None):
    """Enerji ortalaması; eşit olmayan sürelerde zaman ağırlığı (s.18, EK-IV)."""
    values = list(levels)
    weights = [1.0]*len(values) if durations is None else list(durations)
    if not values or len(values)!=len(weights) or not all(map(valid, values+weights)):
        return None
    if any(float(w)<=0 for w in weights):
        return None
    highest=max(map(float, values))
    return highest+10*log10(sum(float(w)*10**((float(v)-highest)/10)
                                for v,w in zip(values,weights))/sum(map(float,weights)))

def energy_sum(levels):
    values=list(levels)
    if not values or not all(map(valid,values)):
        return None
    highest=max(map(float,values))
    return highest+10*log10(sum(10**((float(v)-highest)/10) for v in values))

def spectrum_consistency(levels, a_weights, c_weights, weighting, laeq, lceq, censored=False):
    """Kontrol amaçlı bant enerji toplamı; düzeltme ya da uygunluk kararı değildir."""
    levels=list(levels)
    if len(levels)!=len(a_weights) or len(levels)!=len(c_weights) or not all(map(valid,levels)):
        return None
    if weighting not in ("A","Z") or not valid(laeq) or not valid(lceq):
        return None
    a=energy_sum([v+(aw if weighting=="Z" else 0) for v,aw in zip(levels,a_weights)])
    c=energy_sum([v+cw-(aw if weighting=="A" else 0) for v,aw,cw in zip(levels,a_weights,c_weights)])
    return {"A":a, "C":c, "A farkı":a-laeq, "C farkı":c-lceq,
            "Alt sınır etkisi":bool(censored)}

def show_tonal(st, levels, seconds, *, simulated=False):
    rows = tonal_analysis(levels)
    tones = [r["Hz"] for r in rows if r["Sonuç"]=="Tonal"]
    kt = tonal_correction(rows)
    st.caption("EK-V s.79–81 · A ağırlıklı 1/3 oktav · iki doğrudan komşu · eşikler 15/8/5 dB")
    if seconds < 300 or seconds > 900:
        st.warning("Kılavuzdaki 5–15 dk önerisi dışında: saha koşullarını ve süre gerekçesini kaydedin.")
    if tones:
        st.warning("Tonal bantlar: " + ", ".join(f"{f:g} Hz" for f in tones) + " · KT = +6 dB (tek sefer).")
    elif kt is None:
        st.info("Tonalite kararı eksik veya eşikte kalan bantlar nedeniyle kesinleştirilemedi.")
    else:
        st.success("İncelenen bantlarda tonalite tespit edilmedi.")
    st.dataframe(rows, hide_index=True)
    if simulated:
        st.caption("Yalnız eğitim/test simülasyonu. Bantlar ve SVL verileri değiştirilmedi; saha sonucu değildir.")
    return rows, kt

def show_guide_assessment(st):
    import pandas as pd
    st.subheader("Bakanlık kılavuzu · Ölçüm değerlendirme")
    st.caption("2011 kılavuzu s.35–50, 57 ve EK-V s.77–84. Gerçek cihaz çıktısındaki değerleri girin; simülasyon veya SVL üretmez.")
    st.info("Bu ekran teknik değerlendirmedir; güncel mevzuat sınırı ve yetkili uzman değerlendirmesinin yerine geçmez.")
    with st.expander("Saha kontrolü ve rapor bilgileri", expanded=True):
        st.text_input("Tesis / ölçüm noktası", key="guide_point")
        st.text_input("Cihaz / seri numarası / kalibratör", key="guide_device")
        st.text_input("Ölçüm tarihi, saati, kaynak işletim koşulları", key="guide_time")
        c1,c2=st.columns(2)
        before=c1.number_input("Ön kalibrasyon (dB)", value=None, key="guide_cal_before")
        after=c2.number_input("Son kalibrasyon (dB)", value=None, key="guide_cal_after")
        if valid(before) and valid(after):
            st.write(f"Ön/son kalibrasyon farkı: {abs(after-before):.2f} dB")
        else:
            st.warning("Her ölçüm serisi öncesi ve sonrası kalibrasyon kaydı gerekli (s.26–27,67).")
        st.text_input("Ses ölçer ve kalibratör periyodik kalibrasyon tarihleri",key="guide_cal_dates")
        st.caption("Kılavuz EK-II: kalibratör için 1 yıl, ses ölçer için 2 yıl tavsiye edilir. Kabul toleransı kullanılan güncel standarda göre doğrulanmalıdır.")
        place=st.radio("Ölçüm ortamı", ["Dış ortam","İç ortam"], key="guide_place")
        c1,c2=st.columns(2)
        h=c1.number_input("Mikrofon yüksekliği (m)", min_value=0.0,value=None,key="guide_height")
        d=c2.number_input("Yansıtıcı yüzey uzaklığı (m)", min_value=0.0,value=None,key="guide_wall")
        if place=="Dış ortam":
            wind=c1.number_input("Rüzgâr hızı (m/s)",min_value=0.0,value=None,key="guide_wind")
            rain=c2.checkbox("Yağış var",key="guide_rain")
            if rain:
                st.error("Kılavuz s.50: yağış sırasında ölçüm yapılmamalı.")
            if wind is not None and wind>5:
                st.warning("Kılavuz s.48: >5 m/s rüzgârda ölçüm yapılmamalı; yüksek seviyeli ses ve rüzgâr santrali istisnaları raporlanmalı.")
            st.checkbox("Rüzgârlık kullanıldı",key="guide_windscreen")
            if h is not None and not 1.2<=h<=1.5:
                st.warning("Genel dış ortam mikrofon yüksekliği 1,2–1,5 m; istisnayı kaydedin.")
            if d is not None and d<3.5:
                st.warning("Yansıtıcı yüzey için genel mesafe 3,5 m. Alan yetersizse 1 m ve −2,5 dB düzeltmesi; baskın ton istisnasını uzman değerlendirmeli.")
        else:
            rain=False
            st.caption("Genel iç ortam: en az 3 nokta; yüzeylerden 0,5–1 m, açıklıklardan 1–1,5 m, noktalar arasında ≥0,7 m. Düşük frekans için köşe ölçümü; s.37,84.")
            n=st.number_input("İç ortam ölçüm noktası sayısı",min_value=1,value=3,step=1,key="guide_n")
            spread=st.number_input("Noktalar arası en büyük fark (dBA)",min_value=0.0,value=None,key="guide_spread")
            if n<3:
                st.warning("Genel kural en az 3 nokta; yalnız A ağırlıklı ve düşük frekans etkisi önemsizse istisna değerlendirilebilir.")
            if spread is not None and spread>5 and n<5:
                st.warning("Noktalar arası fark 5 dBA'yı geçerse kılavuz 5 ölçüm noktası öngörür.")
        st.text_area("Saha notu: sıcaklık, nem, rüzgâr yönü, kroki, kaynak-alıcı, süre gerekçesi, istisnalar",key="guide_notes")
    st.markdown("**Kaynak ve arka plan · s.47**")
    a,b,c=st.columns(3)
    total=a.number_input("Kaynak açık LAeq",value=None,format="%.2f",key="guide_total")
    bg=b.number_input("Kaynak kapalı LAeq",value=None,format="%.2f",key="guide_bg")
    minutes=c.number_input("Ölçüm süresi (dk)",min_value=0.1,value=5.0,key="guide_minutes")
    source=pure_source(total,bg)
    if valid(total) and valid(bg):
        st.write(f"Fark: {total-bg:.2f} dB")
        if source is None:
            st.warning("Fark <3 dB: kaynak ayırt edilemiyor; yeni ölçüm / nokta gerekli.")
        else:
            st.metric("Saf kaynak LAeq (dB(A))",f"{source:.2f}")
    if minutes<5:
        st.warning("Normal ölçümlerde önerilen minimum 5 dk; genel tercih 10 dk (s.39–40).")
    variable_music=st.checkbox("Kararlı olmayan eğlence gürültüsü",key="guide_music")
    if variable_music and minutes<10:
        st.warning("Kararlı olmayan eğlence gürültüsünde mümkünse 10 dk altına inilmemeli (s.40).")
    st.caption("Kaynak açık/kapalı: mümkünse aynı nokta, zaman dilimi ve karşılaştırılabilir koşullar; L90 yalnız s.43'teki özel koşullarda alternatif olabilir.")
    st.markdown("**Tonalite · A ağırlıklı 1/3 oktav Leq**")
    st.caption("20 ve 12.500 Hz, sınırdaki 25 ve 10.000 Hz bantlarının komşuları için gereklidir. Ölçüm alt sınırındaki veya geçersiz bantları boş bırakın. Tonların incelenen kaynağa ait olduğunu doğrulayın; oda modları ve cephe yansıması sonucu etkileyebilir.")
    table=st.data_editor(pd.DataFrame({"Hz":list(BANDS),"Leq dB(A)":[float("nan")]*len(BANDS)}),
        disabled=["Hz"],hide_index=True,key="guide_spectrum",
        column_config={"Leq dB(A)":st.column_config.NumberColumn(format="%.2f")})
    levels=dict(zip(table["Hz"],table["Leq dB(A)"]))
    rows,kt=show_tonal(st,levels,minutes*60)
    st.markdown("**Darbesellik · s.78–79**")
    a,b,c=st.columns(3)
    imax=a.number_input("Imax (dB)",value=None,key="guide_i")
    fmax=b.number_input("Fmax (dB)",value=None,key="guide_f")
    c.number_input("LCpeak (dB(C))",value=None,key="guide_peak")
    st.text_input("Darbe tekrar sayısı / zaman birimi",key="guide_impulse_count")
    ki=impulse_correction(imax,fmax)
    if ki is not None:
        st.write(f"Imax − Fmax = {imax-fmax:.2f} dB · KI = +{ki:.2f} dB")
    st.markdown("**Düşük frekans · s.82–84**")
    lc=st.number_input("Aynı ses ve sürenin LCeq (dB(C))",value=None,key="guide_lc")
    aud=st.radio("Düşük frekans duyulabilirlik değerlendirmesi",
                 ["Belirlenmedi","Duyulabilir","Duyma eşiğinin altında"],key="guide_aud")
    kl=low_frequency_correction(total,lc,{"Belirlenmedi":None,"Duyulabilir":True,"Duyma eşiğinin altında":False}[aud])
    if valid(total) and valid(lc):
        st.write(f"LCeq − LAeq = {lc-total:.2f} dB")
    if kl is not None:
        st.write(f"Düşük frekans düzeltmesi: +{kl:g} dB")
    elif valid(total) and valid(lc):
        st.info("Duyulabilirlik doğrulanmadan düşük frekans düzeltmesi kesinleştirilemez.")
    st.markdown("**Etkilenim seviyesi (LR) · s.77,83**")
    confirmed=st.checkbox("Veriler aynı kaynağa ait, karşılaştırılabilir ve geçerli; karakteristikler kaynağa atfedildi.",key="guide_confirm")
    if rain:
        st.error("Dış ortamda yağışlı ölçüm için LR kesinleştirilmez.")
        return
    if not (valid(before) and valid(after)):
        st.info("Ön ve son kalibrasyon kayıtları eksik; LR kesinleştirilmez.")
        return
    if source is None or any(v is None for v in (kt,ki,kl)) or not confirmed:
        st.info("LR için saf kaynak, üç karakteristik değerlendirmesi ve veri doğrulaması gerekli.")
        return
    positive=[v for v in (kt,ki,kl) if v>0]
    correction=sum(positive)
    if len(positive)>1:
        relation=st.radio("Düzeltmelerin frekans ilişkisi",["Belirlenmedi","Aynı frekanslarda","Farklı frekanslarda","Karma / uzman hesabı"],key="guide_relation")
        if relation=="Belirlenmedi":
            st.info("Aynı frekansta en büyük, farklı frekanslarda ayrı düzeltme uygulanır. İlişkiyi doğrulayın.")
            return
        if relation=="Aynı frekanslarda":
            correction=max(positive)
        elif relation=="Karma / uzman hesabı":
            correction=st.number_input("Uzman tarafından hesaplanan toplam düzeltme (dB)",min_value=max(positive),max_value=sum(positive),value=None,key="guide_manual_k")
            if correction is None:
                return
    st.metric("LR (dB(A))",f"{source+correction:.2f}")
    st.caption(f"Saf kaynak {source:.2f} + düzeltme {correction:.2f} dB. Otomatik yasal uygunluk kararı verilmez.")

"""Deterministic Turkish training templates and a separate development set.

All sentences were authored for this contribution under the repository's MIT
license; no private conversations or external datasets are included. These are
training data, not runtime rules. Existing text2date calendar conventions apply:
"N units ago" names that calendar unit; rolling windows include the anchor;
before/after are exclusive; approximate thirds use early/mid/late.

The development examples are authored separately below. Their normalized
questions are excluded from generated training rows. Do not use test_tr rows
to change this generator or choose model checkpoints.

    python -m training.data.tr_templates --n 60000 --seed 41 \
        --out data/train_tr_templates.jsonl --dev-out data/tune_tr.jsonl
"""

import argparse
import calendar
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from text2date.resolve import resolve

MONTHS = ("ocak", "şubat", "mart", "nisan", "mayıs", "haziran",
          "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık")
M_CODES = ("jan", "feb", "mar", "apr", "may", "jun",
           "jul", "aug", "sep", "oct", "nov", "dec")
WEEKDAYS = ("pazartesi", "salı", "çarşamba", "perşembe",
            "cuma", "cumartesi", "pazar")
W_CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
UNITS = {"day": "gün", "week": "hafta", "month": "ay", "year": "yıl"}
ONES = ("", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
TENS = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
SUBJECTS = (
    "toplantı", "görüşme", "seyahat", "alışveriş", "konser", "ders", "antrenman",
    "muayene", "ödeme", "sipariş", "onarım", "sunum", "deney", "randevu",
    "aile ziyareti", "proje", "telefon konuşması", "müşteri görüşmesi",
    "kod incelemesi", "ev arama", "yemek", "yürüyüş", "ölçüm", "tasarım",
)
# Adverbial contexts can surround every period without inventing another date.
CONTEXTS = (
    "{} neler konuşuldu?", "{} hangi notları almışım?", "{} olanları bul",
    "{} neye karar verdik?", "{} yapılan işleri göster", "{} ne olmuştu",
    "{} tuttuğum kayıtları aç", "{} çekilen fotoğraflar", "{} yazılan mesajlar",
    "{} aldığım karar neydi?", "{} hangi sorun çıktı?", "{} yaptığımız değişiklikler",
    "{} ne planlamıştık?", "{} kiminle görüştüm?", "{} ne satın almışım?",
    "{} bütçe nasıldı?", "{} nereye gittik?", "{} kim aradı?",
    "{} üzerinde çalıştığımız konular", "{} paylaştığım dosyalar",
    "{} hangi deneyi yaptık?", "{} yapılan harcamalar", "{} alınan sonuçlar",
    "{} hangi hatayı çözmüştük?", "{} ziyaret ettiğim yerler", "{} yazdıklarımı getir",
    "{} toplantı notlarını arıyorum", "{} gelen e-postaları bul",
    "bana {} ne yaptığımızı hatırlat", "bakabilir misin, {} ne konuşmuştuk?",
    "şunu merak ettim: {} hangi kararı aldık?", "kayıtlara göre {} neler olmuş?",
    "notlarımdan {} olanları çıkar", "konuşmalar arasından {} olanları bul",
    "bir göz at: {} ne yapmışız?", "şu not lazım: {} neye karar vermiştik?",
    "hatırlamıyorum, {} hangi işi bitirdim?", "lütfen {} yazışılanları getir",
    "özet çıkarır mısın, {} neler olmuş?", "{}",
)
CODE_CONTEXTS = (
    "{} deploy loglarını bul", "{} benchmark sonuçlarını getir",
    "{} yaptığımız code review notları", "{} training run nasıl bitmişti?",
    "{} memory pipeline için ne değiştirdik?", "{} açılan issue kayıtları",
    "{} release hakkında ne konuşuldu?", "{} inference latency ölçümleri",
    "debug için {} incident raporlarına bakalım", "{} checkpoint sonuçlarını göster",
)
NEG_CONTEXTS = (
    "{}", "şunu bul: {}", "bana şunu hatırlat: {}", "şuna bakar mısın: {}",
    "notlarda bunu ara: {}", "şu konuyu açar mısın: {}", "sorun şu: {}",
    "mesajların içinde {} yazıyordu", "bir kontrol et: {}", "merak ettiğim şey: {}",
    "bunu anlamadım: {}", "şu ayrıntıyı getir: {}", "buna bak: {}",
    "kayıtlardan şunu çıkar: {}", "yardım eder misin, {}",
)
NEG_SENTENCES = (
    "mutfaktaki ocak neden yanmıyor", "ocak için hangi sigortayı almıştık",
    "iki sözcük arasındaki aralık çok geniş", "tablodaki aralık ayarı bozuldu",
    "pazar araştırmasını hangi ekip yapıyor", "pazar yerinde hangi satıcıyı seçtik",
    "şu cümleyi yeniden yaz", "bu fonksiyonu türkçe yaz", "yaz lastiği hangi ölçüde",
    "kış lastiğinin basıncı kaç olmalı", "sonbahar renkleri tasarımda hoş duruyor",
    "ilkbahar alerjisinin adını hatırlat", "Eylül Hanım hangi klasörü paylaşmış",
    "Nisan Hanım'a hangi belgeyi gönderdik", "Bahar Hanım'ın telefon numarası ne",
    "Doğa ile hangi filmi konuşmuştuk", "Cuma adlı karakter hangi romandaydı",
    "Ay ışığının fotoğraftaki etkisini anlat", "yıldız haritasındaki Ay nerede",
    "haftalık rapor şablonunu göster", "aylık ödeme tutarı ne kadardı",
    "yıllık üyelik ücretini bul", "günlük tutmak için hangi uygulamayı seçtik",
    "günlük protein hedefim ne", "her pazartesi yedek alacak şekilde ayarla",
    "her ay aynı faturayı ödüyoruz", "her yıl bakım gerekiyor",
    "her cuma toplantı yapma kararını kim aldı", "iki haftada bir rapor hazırlanacak",
    "günde üç kere bildirim geliyor", "iki gün süren kursun adı ne",
    "üç aylık abonelik kaç lira", "bir yıllık garantinin kapsamı ne",
    "iki hafta sürecek araştırma için bütçe lazım", "yarım günlük izin yeterli mi",
    "son sayfadaki dipnotu bul", "son adımı yanlış anlamışım",
    "bir sonraki adımı anlat", "gelecek zaman eki nasıl kullanılıyor",
    "geçmiş zamanla ilgili dilbilgisi notu", "bugünün işini yarına bırakma atasözünü açıkla",
    "dün dündür bugün bugündür sözünü kim söylemiş", "yarınlar bizim şarkısının adı",
    "yaz geldi cümlesini ingilizceye çevir", "doğum günüm için ne alayım",
    "taşındığımız günün fotoğrafını bul", "mezuniyet törenimin notları nerede",
    "saat üçteki görüşmenin konusu ne", "08:30 alarmının sesini değiştir",
    "öğleden sonra toplantısı hangi odada", "bu kişinin yaşı otuz iki",
    "iki yaşındaki kedinin adı ne", "günün fırsatı ürününde indirim var",
    "ayın çalışanı ödülünü kim kazandı", "yılın otomobili ödülünü araştır",
    "mevcut model sürümünü kontrol et", "şimdiki ayarları kaydet",
    "tarih alanının veri tipi yanlış", "randevu sisteminin API adresini bul",
    "türkçe karakterler bozuk görünüyor", "ekim makinesinin parçası kırılmış",
    "fidan ekim yöntemi nasıldı", "kapının aralık kalması sorun olur mu",
    "bu ölçümde güven aralığı çok geniş", "veri akışında hafta alanı eksik",
    "son kalan dosyayı aç", "gelecek bölümün başlığını değiştir",
    "yazılımın adı Monday.com", "Black Friday kampanyasının logosunu çiz",
    "Friday Night Lights dizisini konuşmuştuk", "2024 isimli klasörü yeniden adlandır",
    "Office 2019 lisansını nereden almıştık", "Windows 2000 sanal makinesi açılmıyor",
    "bir gün mutlaka bu projeyi bitireceğiz", "bana herhangi bir tarih uydurma",
)
NEG_TOPICS = (
    "hangi klasöre kaydedildi", "hangi cihazdaydı", "kim tarafından açıldı",
    "neden hata veriyor", "kime aitti", "hangi ayarı değiştirmiştik",
    "içindeki notu bul", "nereden indirilecek", "açıklamasını getir",
    "sahibini öğren", "ile ilgili kararı hatırlat", "ne anlama geliyor",
)
NEG_FORMS = (
    "port {n}", "hata kodu {n}", "sipariş numarası {n}", "oda numarası {n}",
    "issue #{n}", "ticket {n}", "müşteri kodu {n}", "ürün modeli {n}",
    "{n} liralık ürün", "{n} dolarlık ödeme", "{n} milisaniyelik timeout",
    "{n} satırlık dosya", "{n} tokenlık bağlam", "{n} megabaytlık dosya",
    "sürüm v{n}.3", "build {n}", "fatura numarası {n}", "{n} adımlık ölçüm",
)

def normal(q):
    return re.sub(r"\s+", " ", q.translate(ASCII).casefold()).strip(" .?!")

def number(n, r):
    if r.random() < 0.6:
        return str(n)
    if n < 10:
        return ONES[n]
    if n < 100:
        return " ".join(x for x in (TENS[n // 10], ONES[n % 10]) if x)
    head, rem = divmod(n, 100)
    return " ".join(x for x in (
        "" if head == 1 else ONES[head], "yüz",
        TENS[rem // 10], ONES[rem % 10]) if x)

def last_vowel(s):
    return next(c for c in reversed(s.lower()) if c in "aeıioöuü")

def vowel4(s):
    return {"a":"ı", "ı":"ı", "e":"i", "i":"i",
            "o":"u", "u":"u", "ö":"ü", "ü":"ü"}[last_vowel(s)]

def numeral_words(n):
    if n < 10:
        return ONES[n] or "sıfır"
    if n < 100:
        return " ".join(x for x in (TENS[n // 10], ONES[n % 10]) if x)
    if n % 100 == 0:
        return "yüz"
    return numeral_words(n % 100)

def locative(s):
    base = s.lower()
    return ("t" if base[-1] in "fstkçşhp" else "d") + ("a" if last_vowel(base) in "aıou" else "e")

def ordinal(n):
    """Fully spelled ordinal; digit augmentation must not strand an inflection."""
    word = numeral_words(n)
    v = vowel4(word)
    if word.endswith("dört"):
        word = word[:-4] + "dörd"
    return word + ("" if word[-1] in "aeıioöuü" else v) + "nc" + v

def random_anchor(r):
    return date(2018, 1, 1) + timedelta(days=r.randrange(365 * 10))

def relative(r):
    unit = r.choice(["day"]*4 + ["week"]*2 + ["month"]*2 + ["year"])
    if unit == "day":
        n, phrases = r.choice([
            (-2, ["evvelsi gün", "dünden önceki gün", "iki gün önce"]),
            (-1, ["dün", "dün gece", "dün sabah", "dün akşam", "bir gün önce", "dünkü toplantıda"]),
            (0, ["bugün", "bu sabah", "bu akşam", "bugün öğleden sonra", "bugünkü görüşmede"]),
            (1, ["yarın", "yarın sabah", "yarın akşam", "bir gün sonra", "yarınki buluşmada"]),
            (2, ["öbür gün", "yarından sonraki gün", "iki gün sonra"]),
        ])
    else:
        table = {
            "week": [(-2, ["iki hafta önce", "geçen haftadan bir önceki haftada"]),
                     (-1, ["geçen hafta", "önceki hafta", "bir önceki hafta", "geçen haftaki görüşmede"]),
                     (0, ["bu hafta", "içinde bulunduğumuz hafta"]),
                     (1, ["gelecek hafta", "önümüzdeki hafta", "sonraki hafta"])],
            "month": [(-2, ["iki ay önce", "geçen aydan bir önceki ayda"]),
                      (-1, ["geçen ay", "önceki ay", "bir önceki ay", "geçen ayki toplantıda"]),
                      (0, ["bu ay", "içinde bulunduğumuz ay"]),
                      (1, ["gelecek ay", "önümüzdeki ay", "sonraki ay"])],
            "year": [(-2, ["iki yıl önce", "geçen yıldan bir önceki yılda"]),
                     (-1, ["geçen yıl", "geçen sene", "bir önceki yıl", "geçen yılki etkinlikte"]),
                     (0, ["bu yıl", "bu sene", "içinde bulunduğumuz yıl"]),
                     (1, ["gelecek yıl", "gelecek sene", "önümüzdeki yıl"])],
        }
        n, phrases = r.choice(table[unit])
    return r.choice(phrases), f"{unit} {n}", "relative"

def count_period(r):
    unit = r.choice(["day"]*4 + ["week"]*2 + ["month"]*2 + ["year"])
    maxn = {"day":365, "week":52, "month":36, "year":30}[unit]
    n = r.choice([r.randint(2, min(maxn,12))]*4 + [r.randint(13,maxn)])
    word = number(n,r) + " " + UNITS[unit]
    future = r.random() < 0.35
    tail = r.choice(["sonra", "ileride"]) if future else r.choice(["önce", "evvel", "geriye gittiğimizde"])
    return f"{word} {tail}", f"{unit} {n if future else -n}", "counts"

def rolling(r):
    unit = r.choice(["day"]*3 + ["week"]*2 + ["month"]*2 + ["year"])
    n = r.choice([1,2,3,4,6,7,10,12,14,15,20,30])
    if unit == "year":
        n = r.choice([1,2,3,4,5,10])
    if unit == "day" and r.random() < 0.12:
        n = r.choice([1, 2, 3])
        return f"son {n * 24} saatte", f"last {n} day", "rolling"
    word = number(n,r) + " " + UNITS[unit]
    if r.random() < 0.78:
        text = r.choice([f"son {word} içinde", f"son {word} boyunca",
                         f"geride kalan {word} içinde", f"son {word}",
                         f"{word} öncesinden bugüne kadar",
                         f"son {word}{locative(UNITS[unit])}",
                         f"{word}" + {"day":"dür", "week":"dır", "month":"dır", "year":"dır"}[unit]])
        code = f"last {n} {unit}"
    else:
        text = r.choice([f"önümüzdeki {word} boyunca", f"gelecek {word} içinde",
                         f"bugünden itibaren {word} boyunca"])
        code = f"next {n} {unit}"
    return text, code, "rolling"

def weekday(r):
    i = r.randrange(7)
    if r.random() < 0.4:
        return r.choice([f"en son {WEEKDAYS[i]} günü", f"geçen {WEEKDAYS[i]}",
                         f"son geçtiğimiz {WEEKDAYS[i]} günü"]), W_CODES[i], "weekday"
    n, stem = r.choice([(-2,"iki hafta önceki haftanın"),(-1,"geçen haftanın"),
                       (0,"bu haftanın"),(1,"gelecek haftanın"),(2,"iki hafta sonraki haftanın")])
    return f"{stem} {WEEKDAYS[i]} günü", f"week {n} {W_CODES[i]}", "weekday"

def weekend(r):
    n, phrase = r.choice([(-2,"iki hafta önceki hafta sonu"),(-1,"geçen hafta sonu"),
                         (0,"bu hafta sonu"),(1,"gelecek haftanın hafta sonu"),
                         (1,"gelecek haftanın cumartesi ve pazar günleri")])
    return phrase, f"week {n} weekend", "weekend"

def explicit(r):
    y = r.choice([r.randint(1990,2035)]*8 + [r.randint(1800,2199)])
    m = r.randint(1,12)
    maxd = calendar.monthrange(y,m)[1]
    d = r.choice([r.randint(1,maxd)]*3 + [maxd])
    style = r.randrange(5)
    if style == 0:
        q, c = f"{d} {MONTHS[m-1]} {y} tarihinde", f"{y}-{m:02d}-{d:02d}"
    elif style == 1:
        q, c = f"{d:02d}.{m:02d}.{y} günü", f"{y}-{m:02d}-{d:02d}"
    elif style == 2:
        q, c = f"{y}-{m:02d}-{d:02d} tarihinde", f"{y}-{m:02d}-{d:02d}"
    elif style == 3:
        q, c = f"{MONTHS[m-1]} {y} döneminde", f"{y}-{m:02d}"
    else:
        q, c = f"{y} yılında", str(y)
    return q, c, "absolute"

def month_name(r):
    m = r.randrange(12)
    if r.random() < 0.45:
        word = MONTHS[m]
        return f"{word} ayın{locative('ayın')}", M_CODES[m], "month_name"
    n, stem = r.choice([(-1,"geçen yılın"),(0,"bu yılın"),(1,"gelecek yılın")])
    return f"{stem} {MONTHS[m]} ayında", f"year {n} {M_CODES[m]}", "month_name"

def day_in_month(r):
    n, stem = r.choice([(-2,"iki ay önceki ayın"),(-1,"geçen ayın"),
                       (0,"bu ayın"),(1,"gelecek ayın")])
    d = r.randint(1,28)  # every anchor month has this day
    if r.random() < 0.5:
        # Both roles must use digits. Mixing a spelled month offset with a
        # numeric day lets generic renumber() mistake the day for the offset.
        if n == -2:
            stem = "2 ay önceki ayın"
        phrase = f"{stem} {d}. gününde"
    else:
        # Or spell both roles: no shared literal can be renumbered. Keeping
        # numeric ordinals like 8'inci would leave wrong suffixes after a swap.
        phrase = f"{stem} {ordinal(d)} gününde"
    return phrase, f"month {n} day {d}", "day_in_month"

def specific_day(r):
    m = r.randint(1,12)
    d = r.randint(1,calendar.monthrange(2001,m)[1])
    if r.random() < 0.5:
        return f"{d} {MONTHS[m-1]} günü", f"*-{m:02d}-{d:02d}", "day_month"
    n, stem = r.choice([(-1,"geçen yıl"),(0,"bu yıl"),(1,"gelecek yıl")])
    return f"{stem} {d} {MONTHS[m-1]} tarihinde", f"year {n} *-{m:02d}-{d:02d}", "day_month"

def modifier(r):
    mod, term = r.choice([("early","başlarında"),("mid","ortalarında"),
                          ("late","sonlarında"),("h1","ilk yarısında"),("h2","ikinci yarısında")])
    stem, code = r.choice([("bu ayın","month 0"),("geçen ayın","month -1"),
                          ("bu yılın","year 0"),("geçen yılın","year -1")])
    if r.random() < 0.35:
        y = r.randint(1995,2030)
        stem,code = f"{y} yılının",str(y)
    return f"{stem} {term}", f"{mod} {code}", "modified"

def quarter(r):
    if r.random() < 0.5:
        n,phrase=r.choice([(-1,"geçen çeyrekte"),(0,"bu çeyrekte"),(1,"gelecek çeyrekte")])
        return phrase,f"quarter {n}","quarter"
    y=r.randint(2000,2030);q=r.randint(1,4)
    return r.choice([f"{y} yılının {q}. çeyreğinde",f"{y} Q{q} döneminde"]),f"{y} q{q}","quarter"

def season(r):
    word,code=r.choice([("ilkbahar","spring"),("yaz","summer"),("sonbahar","autumn"),("kış","winter")])
    if r.random()<0.5:
        y=r.randint(2000,2030)
        return f"{y} yılının {word} mevsiminde",f"{y} {code}","season"
    n,stem=r.choice([(-1,"geçen yılın"),(0,"bu yılın"),(1,"gelecek yılın")])
    return f"{stem} {word} mevsiminde",f"year {n} {code}","season"

def interval(r):
    y=r.randint(2000,2030);m=r.randint(1,12)
    a=r.randint(1,15);b=r.randint(a+1,calendar.monthrange(y,m)[1])
    left=f"{y}-{m:02d}-{a:02d}";right=f"{y}-{m:02d}-{b:02d}"
    if r.random()<0.5:
        q=f"{a} {MONTHS[m-1]} {y} ile {b} {MONTHS[m-1]} {y} arasında"
    else:
        q=f"{left} ile {right} arasındaki dönemde"
    return q,f"{left} .. {right}","range"

def multiple(r):
    y=r.randint(2000,2030)
    a,b=sorted(r.sample(range(1,13),2))
    return (f"{MONTHS[a-1]} {y} ve {MONTHS[b-1]} {y} dönemlerini ayrı ayrı incele:",
            f"{y}-{a:02d} ; {y}-{b:02d}","multiple")

def open_range(r):
    stem,code=r.choice([("dün","day -1"),("bugün","day 0"),("geçen hafta","week -1"),
                        ("geçen ay","month -1"),("geçen yıl","year -1")])
    y=r.randint(1990,2030)
    if r.random()<0.5:
        stem,code=f"{y} yılı",str(y)
    way=r.choice(["before","after","since"])
    if way=="before":
        return f"{stem} başlamadan önce",f"before {code}","open"
    if way=="after":
        return f"{stem} bittikten sonra",f"after {code}","open"
    return f"{stem} başlangıcından bugüne kadar",f"{code} .. day 0","open"

def fuzzy(r):
    phrase,code=r.choice([
        ("son zamanlarda","recent"),("yakın geçmişte","recent"),("geçenlerde","otherday"),
        ("bir süre önce","while"),("çok uzun zaman önce","longago"),
        ("birkaç gün önce","few day"),("birkaç hafta önce","few week"),
        ("birkaç ay önce","few month"),("birkaç yıl önce","few year"),
        ("bir iki gün önce","couple day"),("bir iki hafta önce","couple week"),
        ("bir iki ay önce","couple month"),("bir iki yıl önce","couple year")])
    return phrase,code,"fuzzy"

def holiday(r):
    phrase,md=r.choice([("yılbaşı günü","01-01"),("cumhuriyet bayramında","10-29"),
                       ("zafer bayramında","08-30"),("ulusal egemenlik ve çocuk bayramında","04-23"),
                       ("atatürk'ü anma gençlik ve spor bayramında","05-19"),
                       ("sevgililer gününde","02-14"),("noel günü","12-25")])
    if r.random()<0.5:
        y=r.randint(2000,2030)
        return f"{y} {phrase}",f"{y}-{md}","holiday"
    return phrase,f"*-{md}","holiday"

def negative(r):
    if r.random()<0.45:
        text=r.choice(NEG_SENTENCES)
    else:
        text=r.choice(NEG_FORMS).format(n=r.choice([r.randint(1900,2099),r.randint(1,9999)]))
        text += " " + r.choice(NEG_TOPICS)
    if r.random()<0.12:
        text += "; " + r.choice(NEG_SENTENCES)
    return r.choice(NEG_CONTEXTS).format(text),"none","none"

FAMILIES=(relative,count_period,rolling,weekday,weekend,explicit,month_name,
          day_in_month,specific_day,modifier,quarter,season,interval,multiple,
          open_range,fuzzy,holiday)
WEIGHTS=(15,13,12,8,3,12,5,5,5,5,3,3,3,2,3,2,1)

# Separate development wording; never read from, or copied into, training sets.
# Repeated subjects/styles here remain one semantic group, not extra independent evidence.
DEV = [
("Bana dün verdiğimiz sözleri anımsatır mısın?", "day -1", "relative"),
("Bugün aklıma gelen fikrin notunu kaybetmişim.", "day 0", "relative"),
("Yarına hazırladığımız gündemde neler var acaba?", "day 1", "relative"),
("Evvelsi günkü görüşmeden aklımda pek bir şey kalmadı.", "day -2", "relative"),
("Öbür güne koyduğumuz randevu için ne gerekiyor?", "day 2", "relative"),
("Dün gece konuşmayı nerede bırakmıştık?", "day -1", "relative"),
("Bu sabah gönderdiğim belgenin adı neydi?", "day 0", "relative"),
("Yarın akşam yemeğine kimler gelecek?", "day 1", "relative"),
("Bir önceki haftada ayırdığımız bütçeyi hatırlamıyorum.", "week -1", "relative"),
("Bu haftaya ilişkin özet hazır mı?", "week 0", "relative"),
("Önümüzdeki haftaya aldığımız işleri sıralar mısın?", "week 1", "relative"),
("Geçen ay bıraktığımız taslak hangi klasörde?", "month -1", "relative"),
("Bu aya ait ödeme dökümü lazım.", "month 0", "relative"),
("Gelecek ay için hazırlanan yol haritasını aç.", "month 1", "relative"),
("Geçen seneye dair fotoğrafları toparlamak istiyorum.", "year -1", "relative"),
("Bu sene hangi hedefleri belirledik?", "year 0", "relative"),
("Önümüzdeki seneye ait tahminleri yan yana koy.", "year 1", "relative"),
("Tam yedi gün önce ne satın almıştım?", "day -7", "counts"),
("On bir gün evvel aldığım mesaja ulaşmam gerek.", "day -11", "counts"),
("Otuz gün önce hangi denemeyi yapmıştık?", "day -30", "counts"),
("100 gün önceki ölçüm sonuçlarını arşivden getir.", "day -100", "counts"),
("İki hafta önce yürüttüğümüz tartışmanın sonucu ne?", "week -2", "counts"),
("Sekiz hafta evvel ne karara varmışız?", "week -8", "counts"),
("Üç ay önce başladığımız işin notu var mı?", "month -3", "counts"),
("On sekiz ay önceki kaydın içeriğini anımsat.", "month -18", "counts"),
("Dört yıl evvel yazılmış notlara göz atalım.", "year -4", "counts"),
("Beş gün sonrasına ne koymuşuz?", "day 5", "counts"),
("Üç hafta sonra nasıl bir programımız olacak?", "week 3", "counts"),
("Altı ay sonra yapmayı planladığımız şey neydi?", "month 6", "counts"),
("İki yıl sonrasına ilişkin tahminleri bul.", "year 2", "counts"),
("Son beş günde alınan kararları tek yerde topla.", "last 5 day", "rolling"),
("Geride kalan iki hafta boyunca kimlerle görüşmüşüm?", "last 2 week", "rolling"),
("Son dokuz ayda yaşananları özetleyebilir misin?", "last 9 month", "rolling"),
("Son üç yıldaki önemli değişimleri konuşalım.", "last 3 year", "rolling"),
("Önümüzdeki on gün boyunca kime ne söz verdim?", "next 10 day", "rolling"),
("Gelecek dört hafta içinde yapacaklarımızı listele.", "next 4 week", "rolling"),
("Bugünden itibaren iki ay boyunca hangi görevler var?", "next 2 month", "rolling"),
("Son 24 saatte ne konuştuğumuzu getir.", "last 1 day", "rolling"),
("Geçen haftanın pazartesi günü kim aramıştı?", "week -1 mon", "weekday"),
("Bu haftanın cuma günü için hazırladığım notu göster.", "week 0 fri", "weekday"),
("Gelecek haftanın çarşamba gününe ne ayarladık?", "week 1 wed", "weekday"),
("İki hafta önceki haftanın salı günü ne yapmıştık?", "week -2 tue", "weekday"),
("En son perşembe günü ne karara varıldı?", "thu", "weekday"),
("Geçen pazar yaşanan olayın ayrıntıları lazım.", "sun", "weekday"),
("Bu hafta sonuna ilişkin planlarımız değişti mi?", "week 0 weekend", "weekend"),
("Geçen hafta sonu çektiğim görüntüler nerede?", "week -1 weekend", "weekend"),
("Gelecek haftanın hafta sonu yapılacak etkinliği hatırlat.", "week 1 weekend", "weekend"),
("12 şubat 2024 tarihinde kimle görüştüğümü bul.", "2024-02-12", "absolute"),
("29.02.2024 tarihli faturayı kaydetmiştik.", "2024-02-29", "absolute"),
("2023-08-31 günündeki konuşmanın dökümü var mı?", "2023-08-31", "absolute"),
("Nisan 2022 döneminin bütçe kararı lazım.", "2022-04", "absolute"),
("2017 yılında yaptığımız değişiklikler neler?", "2017", "absolute"),
("15 ağustos günü nereye gitmişiz?", "*-08-15", "day_month"),
("Geçen yıl 7 haziran tarihinde ne olmuş?", "year -1 *-06-07", "day_month"),
("Bu yıl 23 eylül gününe koyduğumuz toplantıyı aç.", "year 0 *-09-23", "day_month"),
("Geçen ayın 13. gününde yazdığım mesajı bul.", "month -1 day 13", "day_in_month"),
("Bu ayın yirmi birinci gününde hangi karar alındı?", "month 0 day 21", "day_in_month"),
("Gelecek ayın 8. gününe hangi işi planladık?", "month 1 day 8", "day_in_month"),
("Mart ayında yapılan sunumu kime yolladık?", "mar", "month_name"),
("Geçen yılın kasım ayında hangi model kullanıldı?", "year -1 nov", "month_name"),
("Bu yılın temmuz ayına dair tuttuğum notları seç.", "year 0 jul", "month_name"),
("Geçen ayın ilk yarısında neyi tartışıyorduk?", "h1 month -1", "modified"),
("Bu ayın ortalarında aldığımız karar neydi?", "mid month 0", "modified"),
("Geçen senenin sonlarında proje nasıl gidiyordu?", "late year -1", "modified"),
("2020 yılının ikinci yarısında ne yapmışız?", "h2 2020", "modified"),
("Bu yılın başlarında kiminle anlaşmıştık?", "early year 0", "modified"),
("Geçen çeyreğe ait raporun son hali nerede?", "quarter -1", "quarter"),
("2024 yılının üçüncü çeyreğinde hangi hedefleri koyduk?", "2024 q3", "quarter"),
("2021 yılının kış mevsiminde ne planlamışız?", "2021 winter", "season"),
("Geçen yılın yaz mevsiminde görüştüğüm kişiler kimler?", "year -1 summer", "season"),
("3 mayıs 2024 ile 9 mayıs 2024 arasını özetler misin?", "2024-05-03 .. 2024-05-09", "range"),
("2022-02-10 ile 2022-02-28 arasındaki kayıtlar lazım.", "2022-02-10 .. 2022-02-28", "range"),
("Ocak 2023 ve haziran 2023 dönemlerini karşılaştır.", "2023-01 ; 2023-06", "multiple"),
("2019 yılı başlamadan önce yazılmış belgeleri seç.", "before 2019", "open"),
("2020 yılı bittikten sonra neler değiştirmişiz?", "after 2020", "open"),
("Dünden bugüne kadar hangi haberleri paylaşmışız?", "day -1 .. day 0", "open"),
("Son zamanlarda neyi sıkça konuşuyorum?", "recent", "fuzzy"),
("Birkaç gün önce bahsettiğim fikri hatırlat.", "few day", "fuzzy"),
("Bir süre önce konuştuğumuz kitabın adı neydi?", "while", "fuzzy"),
("2024 cumhuriyet bayramında nereye gitmiştik?", "2024-10-29", "holiday"),
("2023 zafer bayramında yapılan planı getir.", "2023-08-30", "holiday"),
("Yılbaşı günü yediğimiz yemeğin tarifi var mı?", "*-01-01", "holiday"),
("Ocak ateş almıyor, hangi servisi aramıştık?", "none", "none"),
("Metindeki satır aralığı niye böyle geniş?", "none", "none"),
("Bahar'a gönderdiğim taslağı geri bulabilir miyiz?", "none", "none"),
("Eylül isimli arkadaşım hangi şehre taşınmıştı?", "none", "none"),
("Pazar payını artırmak için aldığımız karar ne?", "none", "none"),
("Bu cevabı bir de türkçe yaz lütfen.", "none", "none"),
("Kış lastiği için önerilen markayı hatırlat.", "none", "none"),
("İki haftalık eğitim programının ücretini bul.", "none", "none"),
("Her çarşamba otomatik yedek alma ayarı nerede?", "none", "none"),
("Aylık üyeliği hangi kartla ödüyorum?", "none", "none"),
("39 yaşındaki kuzenimin mesleğini unuttum.", "none", "none"),
("Saat 14:15'teki toplantının linki hangisi?", "none", "none"),
("Son slayttaki grafiği kim hazırlamıştı?", "none", "none"),
("Bir sonraki aşamanın giriş koşulları ne?", "none", "none"),
("Şu 2025 numaralı sipariş ne durumda?", "none", "none"),
("1999 lira olan kulaklığın modelini bul.", "none", "none"),
("5000 ms timeout değerini nerede tanımladık?", "none", "none"),
("v2024.8 release dosyasını hangi sunucuya koyduk?", "none", "none"),
("Doğum günüme çağıracağım kişileri konuşmuştuk.", "none", "none"),
("Mezun olduğum günün kaydı var mı?", "none", "none"),
("Monday.com yerine hangi uygulamayı önermiştin?", "none", "none"),
("Windows 2000 sürücüsü hangi arşivde?", "none", "none"),
("Bir yıllık veri saklama süresi yeterli mi?", "none", "none"),
("Günün menüsü diye geçen dosyayı getir.", "none", "none"),
("Şimdiki ses ayarımı bir daha söyler misin?", "none", "none"),
("İkinci denemenin sonucunu bulabilir misin?", "none", "none"),
("Tarih kolonunu neden string tutuyoruz?", "none", "none"),
("Bir gün olur şarkısını kim söylüyordu?", "none", "none"),
("İki arkadaş arasındaki yaş farkı on yılmış.", "none", "none"),
("Günlük çalışma süresini hangi ölçüyle hesapladık?", "none", "none"),
]

DEV += [
("Dünkü training run sonucunda loss kaç olmuş?", "day -1", "relative"),
("Geçen haftaki recall sweep raporunu bulur musun?", "week -1", "relative"),
("Son on gündeki deployment notlarında hangi regression var?", "last 10 day", "rolling"),
("Bu ayın ilk yarısında inference latency için ne denedik?", "h1 month 0", "modified"),
("2024-06-18 tarihli benchmark run nerede saklanıyor?", "2024-06-18", "absolute"),
("Gelecek haftanın perşembesi yapılacak code review için ne hazır?", "week 1 thu", "weekday"),
("Üç ay evvel fine-tuning için seçtiğimiz checkpoint hangisiydi?", "month -3", "counts"),
("Önümüzdeki altı günde hangi integration testlerini koşturacağız?", "next 6 day", "rolling"),
("Port 2024 için firewall exception açmış mıydık?", "none", "none"),
("Şu modelde context window limiti 4096 token mıydı?", "none", "none"),
("Daily backup job niye fail oluyor?", "none", "none"),
("Release v2025.12 içindeki breaking change ne?", "none", "none"),
("Weekly report template dosyasını hangi branch'e koyduk?", "none", "none"),
("Timeout 2000 ms iken request neden kesiliyor?", "none", "none"),
("Son pipeline stage içindeki retry policy ne?", "none", "none"),
("İki günlük training için GPU budget hesapladık mı?", "none", "none"),
]

def development(seed=1701):
    r=random.Random(seed)
    out=[]
    for i,(q,code,kind) in enumerate(DEV):
        variants=[(q,"native"),(q.translate(ASCII).lower(),"ascii")]
        for style_q,style in variants:
            anchor=random_anchor(r)
            out.append(make_row(style_q,code,kind,style,anchor,
                                group=f"tr-dev-{i:03d}"))
    return out

def make_row(q,code,kind,style,anchor,group=None):
    spans=resolve(code,datetime.combine(anchor,datetime.min.time()).replace(hour=12))
    if code!="none" and not spans:
        raise ValueError(f"Unresolvable code: {code!r}")
    row={"q":q,"code":code,"kind":kind,"lang":"tr","style":style,
         "anchor":anchor.isoformat(),
         "ranges":[[d.isoformat() if d else None for d in span] for span in spans]}
    if group is not None:
        row["group"]=group
    return row

FUTURE_CONTEXTS = (
    "{} neler planladık?", "{} yapılacak işleri getir",
    "{} kiminle görüşeceğiz?", "{} nereye gideceğiz?",
    "{} yapılması gerekenler", "{} hangi etkinlikler var?",
    "{} için nasıl bir program hazırladık?", "{} olan randevularımı göster",
    "{} kim gelecek?", "{} ne yapmayı düşünüyorduk?",
    "{} yazışmalarında geçen planlar", "bana {} için verilen sözleri hatırlat",
    "takvimde {} için ayrılan işler", "{} görev listemizi aç", "{}",
)

def generate(n,seed,excluded=()):
    r=random.Random(seed)
    seen=set()
    banned={normal(q) for q in excluded}
    rows=[]
    tries=0
    while len(rows)<n:
        tries+=1
        if tries>n*200:
            raise RuntimeError("Template space exhausted before requested unique count")
        anchor=random_anchor(r)
        if r.random()<0.30:
            phrase,code,kind=negative(r)
            q=phrase
        else:
            fn=r.choices(FAMILIES,WEIGHTS,k=1)[0]
            phrase,code,kind=fn(r)
            spans=resolve(code,datetime.combine(anchor,datetime.min.time()).replace(hour=12))
            future=code.startswith("next ") or bool(spans and spans[0].start and spans[0].start > anchor)
            q=r.choice(FUTURE_CONTEXTS if future else CONTEXTS).format(phrase)
        style="native"
        if code!="none" and r.random()<0.13:
            contexts = (("{} deploy planlarını getir", "{} benchmark için ne ayarladık?",
                         "{} release hazırlıkları", "{} training run için plan ne?",
                         "{} code review gündemini göster") if future else CODE_CONTEXTS)
            q=r.choice(contexts).format(phrase)
            style="code_switch"
        if r.random()<0.22:
            q=q.translate(ASCII)
            style="ascii" if style=="native" else "ascii_code_switch"
        if r.random()<0.04:
            q=q.replace("i","İ").replace("ı","I").upper()
            style+=":caps"
        elif r.random()<0.65:
            q=q.lower()
        if r.random()<0.12:
            q=r.choice(["kanka ","ya ","bi bak, ","şunu hatırlatsana: "])+q
        key=normal(q)
        # Exclude both exact and accent/case-normalized development matches.
        if key in seen or key in banned or len(q.encode("utf-8"))>245:
            continue
        try:
            item=make_row(q,code,kind,style,anchor)
        except ValueError:
            continue
        seen.add(key)
        rows.append(item)
    return rows

def write_rows(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    content="".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows)
    p.write_text(content,encoding="utf-8")
    print(json.dumps({"path":str(p),"rows":len(rows),
        "sha256":hashlib.sha256(content.encode()).hexdigest(),
        "kinds":dict(Counter(x["kind"] for x in rows)),
        "styles":dict(Counter(x["style"] for x in rows))},ensure_ascii=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n","--count",type=int,default=60000)
    ap.add_argument("--seed",type=int,default=41)
    ap.add_argument("--out",required=True)
    ap.add_argument("--dev-out")
    a=ap.parse_args()
    dev=development()
    rows=generate(a.n,a.seed,(x["q"] for x in dev))
    write_rows(a.out,rows)
    if a.dev_out:
        write_rows(a.dev_out,dev)

if __name__=="__main__":
    main()

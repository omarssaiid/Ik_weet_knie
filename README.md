# Ik Weet Knie — IMU-analyse vóór en na vermoeidheid

Onderzoeksproject met drie draagbare IMU-sensoren (femur voorzijde, femur lateraal, tibia voorzijde) en herhaalde metingen vóór en ná een wall-sit.

## Status en beperkingen

De scripts lezen gegevens in, controleren de synchronisatie, herkennen squat- en landingskandidaten, berekenen voorlopige sensororiëntaties en onderzoeken de onderlinge overeenkomst van de twee femursensoren. **De resultaten zijn geen gevalideerde anatomische varus-valgushoeken en bewijzen geen knie-instabiliteit.** De bij de synchronisatie geschatte tijdcorrectie is voorlopig; het is geen onafhankelijk bewezen klokdrift.

## Bestanden

| Bestand | Functie |
| --- | --- |
| `auto_analyse_wallsit_compleet_stap11.py` | Hoofdanalyse: inlezen, tijdcorrectie, bias, activiteiten, sensorfusie en 3D-femursensoruitlijning. |
| `controle_femursensoren_voor_na.py` | Stap 12: vergelijking van sensoruitlijning vóór versus ná wall-sit. |
| `controle_femursensoren_begin_eind_stap13.py` | Stap 13: begin- versus eindcontrole per opname. |
| `controle_femursensoren_tijdlijn_stap14.py` | Stap 14: tijdsafhankelijke overeenkomst tijdens squats en landingen. |
| `requirements.txt` | Benodigde Python-bibliotheken. |
| `.gitignore` | Voorkomt dat ruwe metingen en video's per ongeluk via Git worden toegevoegd. |

De drie controles importeren het hoofdbestand als Python-module. Laat daarom de oorspronkelijke bestandsnamen intact en plaats ze in **dezelfde map**.

## Lokale mapstructuur

De ruwe meetbestanden staan alleen lokaal en worden niet gedeeld via deze repository.

```text
Ik weet knie/
├── auto_analyse_wallsit_compleet_stap11.py
├── controle_femursensoren_voor_na.py
├── controle_femursensoren_begin_eind_stap13.py
├── controle_femursensoren_tijdlijn_stap14.py
├── requirements.txt
├── README.md
├── .gitignore
└── Loop experiment/               # lokaal; niet naar GitHub uploaden
    └── test_1/
        ├── voor wallsit/          # CSV-bestanden van drie IMU's
        ├── na wallsit/            # CSV-bestanden van drie IMU's
        └── analyse_resultaten/
            └── 00_tijdvakken_controleren.csv
```

De scripts verwachten **bevestigde** tijdvakken in `00_tijdvakken_controleren.csv`. Het hoofdanalysescript stelt bij een ontbrekend tijdvakkenbestand eerst tijdvakken voor; controleer die aan de hand van de video voordat je ze bevestigt.

## Installatie

```powershell
python -m pip install -r requirements.txt
```

## Uitvoeren

Voer uit vanuit de projectmap:

```powershell
python .\auto_analyse_wallsit_compleet_stap11.py
python .\controle_femursensoren_voor_na.py
python .\controle_femursensoren_begin_eind_stap13.py
python .\controle_femursensoren_tijdlijn_stap14.py
```

De analyses schrijven nieuwe rapporten, CSV-bestanden en grafieken weg in `Loop experiment/test_*/analyse_resultaten/` en submappen. De uitkomsten zijn verkennend.

## Gegevensbescherming

Publiceer geen identificeerbare proefpersoonmetingen, afbeeldingen, video's, ingevulde formulieren of toestemmingsgegevens zonder passende toestemming en passende afspraken over opslag en toegang. Deze repository bevat daarom alleen code en documentatie. Controleer bij samenwerking ook de afspraken van de opdrachtgever/opleiding.

## Methodologische aandachtspunten

- Uitlijning van twee sensoren op hetzelfde femur is geen anatomische kalibratie van femur en tibia.
- Verschillen tussen sensoren kunnen worden veroorzaakt door montage, huidbeweging, uitvoering van de oefening, fouten in oriëntatie-estimatie of impacts.
- De code kan niet zelfstandig bepalen welke sensor fysiek is verschoven.
- Voor klinisch interpreteerbare varus-valgushoeken is aanvullende anatomische kalibratie en onafhankelijke validatie nodig.

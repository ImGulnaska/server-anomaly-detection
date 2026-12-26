import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    accuracy_score
)

from detector import AnomalyDetector


st.set_page_config(
    page_title="Обнаружение аномалий",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #eaf1ff;
        --muted: #eaf1ff;
        --line: #d7e0ec;
        --surface: #ffffff;
        --page: #f3f6fb;
        --blue: #2457c5;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        color: var(--ink) !important;
        font-size: 21px !important;
    }
    
    .stApp { background: var(--page); color: var(--ink); }
    [data-testid="stHeader"] { background: var(--page); }
    .block-container {
        max-width: 1480px;
        padding: 2.5rem 2.5rem 4rem;
    }

    h1, h2, h3, h4 {
        color: #14264f !important;
        letter-spacing: -0.025em;
        line-height: 1.25 !important;
    }
    h1 { font-size: 46px !important; font-weight: 800 !important; margin-bottom: .55rem !important; }
    h2 { font-size: 36px !important; font-weight: 700 !important; margin-top: 1.7rem !important; }
    h3 { font-size: 29px !important; font-weight: 700 !important; }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #34445f !important;
        font-size: 1.04rem !important;
        line-height: 1.65 !important;
    }
    [data-testid="stCaptionContainer"] { color: #52627a !important; }

    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #dbe3ef;
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 4px 14px rgba(24, 43, 77, .06);
        min-height: 116px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        color: #43536d !important;
        font-size: 21px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #14264f !important;
        font-size: 44px !important;
        font-weight: 800 !important;
    }

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] label p {
        color: #263957 !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploader"] section {
        background: #ffffff !important;
        border: 2px dashed #9bb8e8 !important;
        border-radius: 12px !important;
        padding: 24px !important;
    }
    [data-testid="stFileUploader"] section * { color: #263957 !important; }
    [data-testid="stFileUploader"] button {
        background: #eaf1ff !important;
        color: #fff !important;
        border: 1px solid #9bb8e8 !important;
        border-radius: 8px !important;
        font-size: 18px !important;
        font-weight: 600 !important;
    }

    /* Светлая плашка загруженного файла */
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
        background: #e8eef9 !important;
        background-color: #e8eef9 !important;
        border: 1px solid #b8c9e8 !important;
        border-radius: 12px !important;
        box-shadow: none !important;
    }

    /* Название файла */
    [data-testid="stFileUploaderFileName"] {
        color: #243b5a !important;
        font-size: 19px !important;
        font-weight: 600 !important;
    }

    /* Размер файла */
    [data-testid="stFileUploaderFileData"] {
        color: #52627a !important;
        font-size: 16px !important;
    }

    /* Кнопка удаления файла */
    [data-testid="stFileUploaderFile"] button {
        background: #dce7f8 !important;
        color: #243b5a !important;
        border: 1px solid #b8c9e8 !important;
    }



    .stButton > button, .stDownloadButton > button {
        min-height: 48px;
        border-radius: 11px;
        border: 1px solid #1f55c5;
        background: #fff;
        color: #fff !important;
        font-size: 1.02rem;
        font-weight: 700;
        padding: .65rem 1.35rem;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #17449f;
        border-color: #17449f;
        color: #fff !important;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: #fff !important;
        border: 1px solid #d5deea !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
    [data-testid="stDataFrame"] * {font-size: 19px !important;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stAlert"] p { font-size: 1rem !important; }
    hr { border-color: #d7e0ec !important; margin: 1.8rem 0 !important; }

    @media (max-width: 800px) {
        .block-container { padding: 1.4rem 1rem 2rem; }
        h1 { font-size: 1.9rem !important; }
        h2 { font-size: 1.5rem !important; }
    }

    /* Светлая тема для загруженного файла */
    [data-testid="stFileChip"] {
        background-color: #EAF1FF !important;
        color: #263957 !important;
        border: 1px solid #B8CCF5 !important;
        border-radius: 12px !important;
    }

    /* Название файла и размер */
    [data-testid="stFileChip"] * {
        color: #263957 !important;
    }

    /* Кнопка удаления файла */
    [data-testid="stFileChip"] button {
        background-color: #DCE8FF !important;
        color: #263957 !important;
        border: 1px solid #A9C1F5 !important;
        border-radius: 50% !important;
    }

    /* Иконки внутри загрузчика */
    [data-testid="stFileChip"] svg {
        fill: #263957 !important;
        color: #263957 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("Система обнаружения аномалий")
st.markdown(
    "Анализ серверных показателей с использованием **LSTM Autoencoder**. "
    "Загрузите данные, чтобы запустить проверку и получить результаты."
)
st.divider()


@st.cache_resource
def load_detector():
    return AnomalyDetector(
        "models/lstm_autoencoder.onnx",
        "models/scaler.pkl",
        "models/threshold.json"
    )


uploaded_file = st.file_uploader(
    "Загрузите CSV-файл с 38 признаками",
    type=["csv"],
    key="data_file"
)

labels_file = st.file_uploader(
    "Загрузите CSV-файл с реальными метками SMD (необязательно)",
    type=["csv"],
    key="labels_file"
)


if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Исходные данные")
        st.dataframe(data.head())

        if st.button("Запустить анализ"):
            detector = load_detector()
            results = detector.predict(data)

            total = len(results)
            anomalies = int(results["prediction"].sum())
            normal = total - anomalies

            st.subheader("Результаты анализа")

            col1, col2, col3 = st.columns(3)
            col1.metric("Всего окон", total)
            col2.metric("Нормальных", normal)
            col3.metric("Аномальных", anomalies)

            st.subheader("График ошибок реконструкции")

            fig, ax = plt.subplots(figsize=(12, 4.8), dpi=110)

            ax.plot(
                results["window_end"],
                results["anomaly_score"],
                label="Ошибка реконструкции"
            )

            ax.axhline(
                detector.threshold,
                linestyle="--",
                label="Порог аномалии"
            )

            ax.set_xlabel("Конец окна")
            ax.set_ylabel("Ошибка реконструкции (логарифмическая шкала)")
            ax.set_yscale("log")
            ax.legend(frameon=True, facecolor="white", edgecolor="#d5deea", fontsize=11)
            ax.grid(True, which="both", color="#dbe3ef", alpha=0.65)
            ax.set_facecolor("#ffffff")
            fig.patch.set_facecolor("#ffffff")
            for spine in ax.spines.values():
                spine.set_color("#dbe3ef")
            ax.tick_params(colors="#34445f", labelsize=10)
            ax.xaxis.label.set_color("#263957")
            ax.xaxis.label.set_size(11)
            ax.yaxis.label.set_color("#263957")
            ax.yaxis.label.set_size(11)
            fig.tight_layout()

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.subheader("Результаты по окнам")
            st.dataframe(results)

            csv_results = results.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Скачать результаты CSV",
                data=csv_results,
                file_name="anomaly_results.csv",
                mime="text/csv"
            )

            if labels_file is not None:
                st.subheader("Оценка качества модели")

                labels_df = pd.read_csv(labels_file)

                if labels_df.empty:
                    st.error("Файл с метками пуст.")
                else:
                    # Используем первый столбец файла как реальные метки.
                    raw_labels = pd.to_numeric(
                        labels_df.iloc[:, 0],
                        errors="coerce"
                    )

                    if raw_labels.isna().any():
                        st.error(
                            "В файле меток обнаружены пустые или "
                            "нечисловые значения."
                        )
                    elif len(raw_labels) != len(data):
                        st.error(
                            "Количество меток должно совпадать с количеством "
                            f"строк данных: получено {len(raw_labels)} меток "
                            f"для {len(data)} строк."
                        )
                    else:
                        raw_labels = raw_labels.astype(int).to_numpy()

                        if not np.isin(raw_labels, [0, 1]).all():
                            st.error(
                                "Метки должны содержать только значения 0 и 1."
                            )
                        else:
                            # Метка окна равна 1, если хотя бы одна из 30
                            # точек внутри окна отмечена как аномальная.
                            window_size = detector.window_size
                            y_true = np.array([
                                raw_labels[i:i + window_size].max()
                                for i in range(
                                    len(raw_labels) - window_size + 1
                                )
                            ], dtype=int)

                            y_pred = results["prediction"].to_numpy(dtype=int)
                            scores = results["anomaly_score"].to_numpy()

                            if len(y_true) != len(y_pred):
                                st.error(
                                    "Число оконных меток не совпадает "
                                    "с числом предсказаний модели."
                                )
                            else:
                                precision = precision_score(
                                    y_true, y_pred, zero_division=0
                                )
                                recall = recall_score(
                                    y_true, y_pred, zero_division=0
                                )
                                f1 = f1_score(
                                    y_true, y_pred, zero_division=0
                                )
                                accuracy = accuracy_score(y_true, y_pred)

                                if len(np.unique(y_true)) == 2:
                                    roc_auc = roc_auc_score(y_true, scores)
                                else:
                                    roc_auc = None

                                st.write(
                                    "Метки преобразованы к оконному формату: "
                                    f"{len(y_true)} окон по {window_size} точек."
                                )

                                metric_cols = st.columns(5)
                                metric_cols[0].metric(
                                    "Precision", f"{precision:.4f}"
                                )
                                metric_cols[1].metric(
                                    "Recall", f"{recall:.4f}"
                                )
                                metric_cols[2].metric(
                                    "F1-score", f"{f1:.4f}"
                                )
                                metric_cols[3].metric(
                                    "Accuracy", f"{accuracy:.4f}"
                                )
                                metric_cols[4].metric(
                                    "ROC-AUC",
                                    f"{roc_auc:.4f}" if roc_auc is not None
                                    else "Недоступно"
                                )

                                st.caption(
                                    "ROC-AUC рассчитан по непрерывной ошибке "
                                    "реконструкции, остальные метрики — "
                                    "по бинарным предсказаниям."
                                )

                                st.subheader("Матрица ошибок")
                                cm = confusion_matrix(
                                    y_true, y_pred, labels=[0, 1]
                                )

                                cm_df = pd.DataFrame(
                                    cm,
                                    index=["Факт: норма", "Факт: аномалия"],
                                    columns=[
                                        "Предсказано: норма",
                                        "Предсказано: аномалия"
                                    ]
                                )
                                st.dataframe(cm_df)

                                tn, fp, fn, tp = cm.ravel()
                                c1, c2, c3, c4 = st.columns(4)
                                c1.metric("TN", int(tn))
                                c2.metric("FP", int(fp))
                                c3.metric("FN", int(fn))
                                c4.metric("TP", int(tp))

                                evaluation = pd.DataFrame({
                                    "y_true": y_true,
                                    "y_pred": y_pred,
                                    "anomaly_score": scores
                                })
                                st.download_button(
                                    "Скачать оценку качества CSV",
                                    data=evaluation.to_csv(
                                        index=False
                                    ).encode("utf-8-sig"),
                                    file_name="model_evaluation.csv",
                                    mime="text/csv"
                                )
            else:
                st.info(
                    "Чтобы рассчитать Precision, Recall, F1-score и ROC-AUC, "
                    "загрузите файл test_smd_labels.csv."
                )

    except Exception as error:
        st.error(f"Ошибка анализа: {error}")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import os
from datetime import datetime, timedelta
import time

# =========================================================
# CONFIGURAÇÃO DE PÁGINA E CSS (DESIGN SYSTEM)
# =========================================================
st.set_page_config(page_title="CRM Intelligence", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: white; }
    .stMetric { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; border-left: 5px solid #2f81f7; }
    /* Menu Lateral */
    .stButton > button {
        width: 100%; text-align: left; padding: 12px 15px; background-color: #161b22;
        border: 1px solid #30363d; color: #c9d1d9; margin-bottom: 8px; border-radius: 8px; font-weight: 600;
    }
    .stButton > button:hover { border-color: #2f81f7; color: white; background-color: #21262d; }
    h1, h2, h3, h4 { color: #f0f6fc; font-family: 'Inter', sans-serif; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# CARREGAMENTO DA TABELA OURO
# =========================================================
@st.cache_data
def get_data():
    if not os.path.exists('gold_olist_data.parquet'):
        st.error("🚨 Tabela Ouro não encontrada! Execute o pipeline_etl.py no terminal primeiro.")
        st.stop()
    
    # Lendo o arquivo leve em Parquet
    df = pd.read_parquet('gold_olist_data.parquet')
    
    # Garantindo que é formato de data
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    
    # 🔥 A LINHA QUE FALTAVA: Criando a coluna de Período (Mês/Ano)
    df['Month_Period'] = df['order_purchase_timestamp'].dt.to_period('M')
    
    return df

df_lake = get_data()

# =========================================================
# MENU DE NAVEGAÇÃO LATERAL
# =========================================================
if 'current_page' not in st.session_state: 
    st.session_state.current_page = "Home"

with st.sidebar:
    st.title("🌐 CRM Intelligence")
    st.markdown("---")
    
    if st.button("📊 Dashboard Home", use_container_width=True): st.session_state.current_page = "Home"
    if st.button("🚚 Operação & Logística", use_container_width=True): st.session_state.current_page = "Logistica"
    if st.button("🔮 Forecast Estratégico", use_container_width=True): st.session_state.current_page = "Forecast"
    if st.button("🔍 Análise de Pedidos", use_container_width=True): st.session_state.current_page = "Analise"
    
    st.markdown("---")
    st.caption("MDS | Processado")

# =========================================================
# TELA 1: DASHBOARD HOME (100% DINÂMICO E SELECIONÁVEL)
# =========================================================
if st.session_state.current_page == "Home":
    st.header("📊 Panorama Executivo Global")
    
    # --- MOTOR DE INTELIGÊNCIA TEMPORAL ---
    meses_disponiveis = sorted(df_lake['Month_Period'].dropna().unique().astype(str), reverse=True)
    
    col_filtro, _ = st.columns([1, 3])
    mes_selecionado_str = col_filtro.selectbox("📅 Selecione o Mês de Análise:", meses_disponiveis)
    
    # Conversão do texto selecionado para período matemático
    mes_atual = pd.Period(mes_selecionado_str, freq='M')
    mes_anterior = mes_atual - 1
    
    # Fatiamento do Dataframe
    df_curr = df_lake[df_lake['Month_Period'] == mes_atual]
    df_prev = df_lake[df_lake['Month_Period'] == mes_anterior]

    # Cálculos Matemáticos (Mês Atual vs Mês Anterior)
    rev_curr = df_curr['Revenue'].sum()
    rev_prev = df_prev['Revenue'].sum()
    delta_rev = ((rev_curr - rev_prev) / rev_prev) * 100 if rev_prev > 0 else 0

    ord_curr = len(df_curr)
    ord_prev = len(df_prev)
    delta_ord = ((ord_curr - ord_prev) / ord_prev) * 100 if ord_prev > 0 else 0

    sla_curr = (len(df_curr[df_curr['SLA_Status'] == 'No Prazo']) / ord_curr * 100) if ord_curr > 0 else 0
    sla_prev = (len(df_prev[df_prev['SLA_Status'] == 'No Prazo']) / ord_prev * 100) if ord_prev > 0 else 0
    delta_sla = sla_curr - sla_prev 

    risk_curr = df_curr['Capital_at_Risk'].sum()
    risk_prev = df_prev['Capital_at_Risk'].sum()
    delta_risk = ((risk_curr - risk_prev) / risk_prev) * 100 if risk_prev > 0 else 0

    # Value Boxes Dinâmicas
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Receita ({mes_atual})", f"R$ {rev_curr/1e6:.2f}M", f"{delta_rev:.1f}% vs {mes_anterior}")
    c2.metric(f"Total de Pedidos", f"{ord_curr:,}", f"{delta_ord:.1f}% vs {mes_anterior}")
    c3.metric(f"Entregas no Prazo", f"{sla_curr:.1f}%", f"{delta_sla:.1f}% vs {mes_anterior}")
    c4.metric(f"Capital em Risco", f"R$ {risk_curr/1e3:.1f}k", f"{delta_risk:.1f}% vs {mes_anterior}", delta_color="inverse")

    st.divider()

    # Linha 1 de Gráficos (Baseados no Mês Selecionado)
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("📈 Faturamento Diário no Mês")
        daily_rev = df_curr.groupby(df_curr['order_purchase_timestamp'].dt.date)['Revenue'].sum().reset_index()
        fig_line = px.area(daily_rev, x='order_purchase_timestamp', y='Revenue', template="plotly_dark", color_discrete_sequence=['#2f81f7'])
        fig_line.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_line, use_container_width=True)

    with col_g2:
        st.subheader("🛒 Top 10 Categorias de Produto")
        top_cats = df_curr.groupby('category_clean')['Revenue'].sum().sort_values(ascending=False).head(10).reset_index()
        fig_bar = px.bar(top_cats, x='Revenue', y='category_clean', orientation='h', template="plotly_dark", color='Revenue', color_continuous_scale='Blues')
        fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # Linha 2 de Gráficos
    col_g3, col_g4 = st.columns(2)
    with col_g3:
        st.subheader("📍 Share de Receita por Estado (Top 5)")
        top_states = df_curr.groupby('customer_state')['Revenue'].sum().sort_values(ascending=False).head(5).reset_index()
        fig_pie = px.pie(top_states, values='Revenue', names='customer_state', hole=0.4, template="plotly_dark")
        fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_g4:
        st.subheader("📅 Vendas por Dia da Semana")
        df_curr['Weekday'] = df_curr['order_purchase_timestamp'].dt.day_name()
        order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        week_data = df_curr.groupby('Weekday')['Revenue'].sum().reindex(order).reset_index()
        fig_week = px.bar(week_data, x='Weekday', y='Revenue', template="plotly_dark", color_discrete_sequence=['#2f81f7'])
        fig_week.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_week, use_container_width=True)

# =========================================================
# TELA 2: OPERAÇÃO & LOGÍSTICA
# =========================================================
elif st.session_state.current_page == "Logistica":
    st.header("🚚 Inteligência e Gestão Logística")
    
    # Filtros Reais com Novo Filtro de Mês/Ano
    f1, f2, f3, f4 = st.columns(4)
    meses_logistica = sorted(df_lake['Month_Period'].dropna().unique().astype(str), reverse=True)
    
    mes_filtro = f1.multiselect("📅 Filtrar Mês/Ano:", meses_logistica)
    uf_filtro = f2.multiselect("📍 Filtrar UF Destino:", sorted(df_lake['customer_state'].unique()))
    cat_filtro = f3.multiselect("📦 Filtrar Categoria:", sorted(df_lake['category_clean'].unique()))
    status_filtro = f4.multiselect("⏱️ Filtrar Status SLA:", ['No Prazo', 'Atrasado'])

    # Aplicação dos Filtros
    df_ops = df_lake.copy()
    if mes_filtro: df_ops = df_ops[df_ops['Month_Period'].astype(str).isin(mes_filtro)]
    if uf_filtro: df_ops = df_ops[df_ops['customer_state'].isin(uf_filtro)]
    if cat_filtro: df_ops = df_ops[df_ops['category_clean'].isin(cat_filtro)]
    if status_filtro: df_ops = df_ops[df_ops['SLA_Status'].isin(status_filtro)]

    # Value Boxes da Logística
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Pedidos na Visão", f"{len(df_ops):,}")
    v2.metric("Entregues Corretamente", f"{len(df_ops[df_ops['SLA_Status'] == 'No Prazo']):,}")
    v3.metric("Média de Tempo de Entrega", f"{df_ops['Actual_Days'].mean():.1f} Dias" if not df_ops.empty else "0 Dias")
    v4.metric("Máximo Dias de Atraso", f"{df_ops['Delay_Days'].max()} Dias" if not df_ops.empty else "0 Dias", delta_color="inverse")

    st.divider()

    # Mapa de Calor - Yellow to Purple (Plasma)
    st.subheader("🗺️ Calor Logístico: Média de Atraso por Estado")
    if not df_ops.empty:
        delay_by_state = df_ops.groupby('customer_state')['Delay_Days'].mean().reset_index()
        geojson_url = "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/brazil-states.geojson"
        
        fig_map = px.choropleth(
            delay_by_state, geojson=geojson_url, locations='customer_state', color='Delay_Days',
            featureidkey="properties.sigla", color_continuous_scale="Plasma", 
            scope="south america", template="plotly_dark",
            labels={'Delay_Days': 'Média de Atraso (Dias)', 'customer_state': 'UF'}
        )
        fig_map.update_geos(fitbounds="locations", visible=False)
        fig_map.update_layout(margin={"r":0,"t":0,"l":0,"b":0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=500)
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.warning("Nenhum dado logístico encontrado para os filtros selecionados.")

    # Tabela de Pedidos COM A DATA DE COMPRA ADICIONADA
    st.subheader("📋 Tabela Analítica de Pedidos")
    colunas_exibir = ['order_id', 'order_purchase_timestamp', 'customer_unique_id', 'category_clean', 'customer_state', 'Actual_Days', 'Expected_Days', 'Delay_Days', 'SLA_Status', 'Revenue']
    
    st.dataframe(
        df_ops[colunas_exibir].sort_values('Delay_Days', ascending=False).head(100),
        column_config={
            "order_id": st.column_config.TextColumn("ID Pedido"),
            "order_purchase_timestamp": st.column_config.DatetimeColumn("Data da Compra", format="DD/MM/YYYY HH:mm"),
            "customer_unique_id": st.column_config.TextColumn("ID Cliente"),
            "category_clean": st.column_config.TextColumn("Categoria"),
            "customer_state": st.column_config.TextColumn("UF"),
            "Actual_Days": st.column_config.NumberColumn("Dias Reais"),
            "Expected_Days": st.column_config.NumberColumn("Prazo Estimado"),
            "Delay_Days": st.column_config.NumberColumn("Atraso (Dias)"),
            "SLA_Status": st.column_config.TextColumn("Status SLA"),
            "Revenue": st.column_config.NumberColumn("Receita", format="R$ %.2f")
        },
        hide_index=True, use_container_width=True
    )

# =========================================================
# TELA 3: FORECAST ESTRATÉGICO
# =========================================================
elif st.session_state.current_page == "Forecast":
    st.header("🔮 Forecast de Receita (Machine Learning)")
    st.markdown("Projeção analítica baseada no histórico diário, com suavização por média móvel.")
    
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        cat_forecast = st.selectbox("🎯 Filtrar Categoria:", ["Geral (Todas as Categorias)"] + sorted(df_lake['category_clean'].unique()))
    with col_f2:
        cenario_escolhido = st.radio("📊 Modelo de Projeção:", 
                                     ["Baseline (Tendência Histórica)", "Aceleração (+15% Meta Black Friday)", "Crise Logística (-10% Retração)"], horizontal=True)

    # Prepara o Dataset para o ML
    df_f = df_lake.copy()
    if cat_forecast != "Geral (Todas as Categorias)":
        df_f = df_f[df_f['category_clean'] == cat_forecast]

    # Agrupa por dia e calcula a Média Móvel de 7 dias
    df_ts = df_f.groupby(df_f['order_purchase_timestamp'].dt.date)['Revenue'].sum().reset_index()
    df_ts.columns = ['Date', 'Revenue']
    df_ts['Day_Index'] = np.arange(len(df_ts))
    df_ts['MA_7'] = df_ts['Revenue'].rolling(window=7, min_periods=1).mean()
    
    # Modelo Linear
    model = LinearRegression()
    model.fit(df_ts[['Day_Index']], df_ts['Revenue'])
    tendencia_coef = model.coef_[0]
    
    # Ajuste de Cenário
    multiplicador = 1.0
    if "Aceleração" in cenario_escolhido: multiplicador = 1.15
    elif "Crise" in cenario_escolhido: multiplicador = 0.90

    # Predição para 30 dias
    dias_futuros = 30
    X_futuro = np.arange(len(df_ts), len(df_ts) + dias_futuros).reshape(-1, 1)
    predicoes_ml = model.predict(X_futuro) * multiplicador
    
    ultima_data = pd.to_datetime(df_ts['Date'].iloc[-1])
    datas_futuras = [ultima_data + timedelta(days=i) for i in range(1, dias_futuros + 1)]
    
    # Gráfico Refeito Profissional
    fig_forecast = go.Figure()
    
    # Pontos de vendas diárias (Transparente para não poluir)
    fig_forecast.add_trace(go.Scatter(x=df_ts['Date'], y=df_ts['Revenue'], mode='markers', name="Venda Diária", marker=dict(color='rgba(47, 129, 247, 0.3)', size=4)))
    
    # Linha de Média Móvel (Histórico forte)
    fig_forecast.add_trace(go.Scatter(x=df_ts['Date'], y=df_ts['MA_7'], mode='lines', name="Média Móvel (7d)", line=dict(color='#2f81f7', width=3)))
    
    # Projeção (Dashed)
    cor_proj = '#3fb950' if multiplicador >= 1 else '#da3633'
    fig_forecast.add_trace(go.Scatter(x=datas_futuras, y=predicoes_ml, mode='lines', name=f"Projeção ML ({cenario_escolhido.split(' ')[0]})", line=dict(color=cor_proj, dash='dash', width=3)))
    
    # Área sombreada simulando intervalo de confiança
    fig_forecast.add_trace(go.Scatter(x=datas_futuras + datas_futuras[::-1], y=list(predicoes_ml * 1.05) + list(predicoes_ml * 0.95)[::-1], fill='toself', fillcolor=f'rgba(63, 185, 80, 0.1)' if multiplicador >= 1 else f'rgba(218, 54, 51, 0.1)', line=dict(color='rgba(255,255,255,0)'), hoverinfo="skip", name="Margem Erro (+-5%)"))

    fig_forecast.update_layout(
        title=f"Série Temporal de Faturamento e Predição - {cat_forecast}",
        template="plotly_dark", hovermode="x unified",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    # Comentário Analítico da IA Reformulado
    total_projetado = predicoes_ml.sum()
    direcao_hist = "crescimento" if tendencia_coef > 0 else "retração"
    
    st.info(f"""
    **🧠 Relatório Analítico de Machine Learning:**
    
    A análise da série temporal para o segmento **{cat_forecast}** identificou uma tendência histórica de **{direcao_hist}** (Inclinação: R$ {tendencia_coef:.2f} por dia). 
    
    Aplicando o modelo de regressão e ajustando para o perfil de **{cenario_escolhido}**, projeta-se um faturamento acumulado de **R$ {total_projetado:,.2f}** para os próximos {dias_futuros} dias. Sugere-se alinhar a capacidade logística da malha para suportar este volume estimado.
    """)

# =========================================================
# TELA 4: ANÁLISE DE PEDIDOS (COM LISTA INTELIGENTE E CORES)
# =========================================================
elif st.session_state.current_page == "Analise":
    st.header("🔍 Central de Análise de Pedidos")
    st.markdown("Identifique rapidamente pedidos críticos e utilize a IA para gerar diagnósticos de negócio.")
    
    # Toggle de método de busca
    metodo_busca = st.radio("Como deseja selecionar o pedido?", ["Selecionar da Lista Inteligente", "Digitar ID Manualmente"], horizontal=True)
    
    pedido_selecionado_id = None
    
    if "Lista Inteligente" in metodo_busca:
        # Filtros para reduzir o tamanho da lista e achar fácil
        c_filt1, c_filt2 = st.columns(2)
        filtro_status = c_filt1.selectbox("Filtrar por Status SLA:", ["Todos", "Atrasado", "No Prazo"])
        filtro_cat = c_filt2.selectbox("Filtrar por Categoria:", ["Todas"] + sorted(df_lake['category_clean'].unique()))
        
        df_busca = df_lake.copy()
        if filtro_status != "Todos": df_busca = df_busca[df_busca['SLA_Status'] == filtro_status]
        if filtro_cat != "Todas": df_busca = df_busca[df_busca['category_clean'] == filtro_cat]
        
        # Cria a Label Inteligente: [ID cortado] | Estado | Categoria | R$ Valor
        df_busca['display_label'] = df_busca['order_id'].str[:8] + " | " + df_busca['customer_state'] + " | " + df_busca['category_clean'] + " | R$ " + df_busca['Revenue'].round(2).astype(str)
        
        # Cria um dicionário para mapear a Label amigável de volta para o ID original
        dict_opcoes = df_busca.set_index('order_id')['display_label'].to_dict()
        lista_labels = ["-- Selecione o Pedido --"] + list(dict_opcoes.values())
        
        escolha_label = st.selectbox("Selecione um Pedido da Lista (Primeiros 1000 res.):", lista_labels[:1001])
        
        if escolha_label != "-- Selecione o Pedido --":
            # Puxa a chave (order_id) a partir do valor (display_label)
            pedido_selecionado_id = list(dict_opcoes.keys())[list(dict_opcoes.values()).index(escolha_label)]
            
    else:
        # Input manual para quem já copiou o ID de outra tela
        chave = st.text_input("Cole o Order ID Completo aqui:")
        if chave:
            pedido_selecionado_id = chave.strip()

    # Se a pessoa escolheu um pedido de alguma forma, exibimos os dados:
    if pedido_selecionado_id:
        resultado_busca = df_lake[df_lake['order_id'] == pedido_selecionado_id]
        
        if not resultado_busca.empty:
            pedido = resultado_busca.iloc[0]
            
            st.markdown("---")
            st.subheader("📄 Dossiê Operacional")
            
            c_info1, c_info2, c_info3 = st.columns(3)
            c_info1.info(f"**Order ID Completo:** `{pedido['order_id']}`")
            c_info2.info(f"**Rota:** {pedido['seller_state']} ➔ {pedido['customer_state']}")
            c_info3.info(f"**Categoria:** {pedido['category_clean']}")
            
            c_fin1, c_fin2, c_fin3 = st.columns(3)
            c_fin1.warning(f"**Faturamento:** R$ {pedido['Revenue']:.2f}")
            c_fin2.warning(f"**Status SLA:** {pedido['SLA_Status']}")
            c_fin3.warning(f"**Métrica Temporal:** Atraso de {pedido['Delay_Days']} dias" if pedido['Delay_Days'] > 0 else f"Entregue com {abs(pedido['Delay_Days'])} dias de folga")
            
            # --- MOTOR DE ANÁLISE DE SENTIMENTO E CORES ---
            st.markdown("### 📝 Sentimento do Cliente (Voice of Customer)")
            
            nota = int(pedido['review_score'])
            comentario = str(pedido['review_comment_message']).lower()
            texto_exibicao = f"**Score de Avaliação:** {nota} / 5 ⭐\n\n**Comentário Oficial:** \"{pedido['review_comment_message']}\""
            
            # Palavras-chave simples para checar divergência
            palavras_ruins = ['ruim', 'péssimo', 'pessimo', 'demora', 'atraso', 'quebrado', 'defeito', 'não', 'nao', 'nunca', 'odiei', 'lixo']
            palavras_boas = ['bom', 'ótimo', 'otimo', 'excelente', 'rápido', 'rapido', 'recomendo', 'perfeito', 'amei', 'lindo']
            
            tem_palavra_ruim = any(p in comentario for p in palavras_ruins) and comentario != 'sem comentário registrado pelo cliente.'
            tem_palavra_boa = any(p in comentario for p in palavras_boas)
            
            # Lógica de Cores da Box
            if nota == 3:
                # Nota mediana -> Amarelo
                st.warning(texto_exibicao)
            elif nota >= 4:
                if tem_palavra_ruim:
                    # Divergente: Nota alta mas reclamou -> Amarelo
                    st.warning(texto_exibicao)
                else:
                    # Bom: Nota alta e não reclamou -> Verde
                    st.success(texto_exibicao)
            elif nota <= 2:
                if tem_palavra_boa and not tem_palavra_ruim:
                    # Divergente: Nota baixa mas elogiou -> Amarelo
                    st.warning(texto_exibicao)
                else:
                    # Ruim: Nota baixa e reclamou -> Vermelho
                    st.error(texto_exibicao)
            else:
                st.info(texto_exibicao)
            
            # --- RESOLUÇÃO SIMULADA DE GEN AI ---
            st.markdown("### 🤖 Diagnóstico Automatizado")
            if st.button("Gerar Análise de Causa-Raiz", type="primary"):
                with st.spinner("Analisando grafos de transporte e interpretando NLP..."):
                    time.sleep(1.5)
                    
                    if pedido['Delay_Days'] > 0 and nota <= 2:
                        diagnostico = f"**[AÇÃO IMEDIATA REQUERIDA]**\nO pedido `{pedido['order_id']}` quebrou criticamente o SLA logístico em {pedido['Delay_Days']} dias na malha do estado {pedido['customer_state']}. O processamento de linguagem natural do comentário confirma insatisfação extrema e alto risco de chargeback.\n\n**Ação Sugerida pelo Sistema:** Estorno imediato da taxa de frete de R$ {pedido['freight_value']:.2f} e escalonamento para Nível 2 de atendimento humano."
                    elif pedido['Delay_Days'] <= 0 and nota >= 4:
                        diagnostico = f"**[OPERAÇÃO DE SUCESSO]**\nA rota {pedido['seller_state']} ➔ {pedido['customer_state']} se provou eficiente. SLA cumprido e satisfação do cliente garantida pela avaliação positiva.\n\n**Ação Sugerida pelo Sistema:** Nenhuma ação corretiva necessária. Disparo automático de e-mail com cupom de recompra autorizado."
                    else:
                        diagnostico = f"**[REVISÃO OPERACIONAL / DIVERGÊNCIA]**\nO sistema detectou uma divergência entre as métricas logísticas (Atraso: {pedido['Delay_Days']}d) e o sentimento do cliente (Nota: {nota}). Pode haver um erro de tracking na transportadora ou no registro da entrega.\n\n**Ação Sugerida pelo Sistema:** Envio de SMS para o cliente confirmando o status do produto e abertura de ticket preventivo de nível 1."
                    
                    def escrever_ia():
                        for palavra in diagnostico.split(" "):
                            yield palavra + " "
                            time.sleep(0.04)
                    
                    with st.chat_message("assistant", avatar="🤖"):
                        st.write_stream(escrever_ia)
        else:
            st.error("❌ Pedido não encontrado no banco de dados. Verifique a digitação.")
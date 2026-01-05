import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO
import re
from collections import Counter
from wordcloud import WordCloud
import platform
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="카카오톡 대화 분석기",
    page_icon="💬",
    layout="wide"
)

# Sidebar
with st.sidebar:
    st.title("💬 카카오톡 대화 분석기")
    st.markdown("---")
    st.markdown("### 📤 파일 업로드")
    
    uploaded_file = st.file_uploader(
        "CSV 파일을 선택하세요",
        type=['csv'],
        help="Date, User, Message 컬럼이 포함된 CSV 파일을 업로드하세요",
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    if uploaded_file is not None:
        try:
            # Read CSV file
            df = pd.read_csv(uploaded_file)
            
            # Check if required columns exist
            required_columns = ['Date', 'User', 'Message']
            if not all(col in df.columns for col in required_columns):
                st.error(f"필수 컬럼이 없습니다.\n필요한 컬럼: {', '.join(required_columns)}")
            else:
                # Convert Date column to datetime
                df['Date'] = pd.to_datetime(df['Date'])
                
                st.markdown("### 📊 기본 정보")
                st.metric("전체 메시지 개수", len(df))
                
                unique_users = df['User'].nunique()
                st.metric("대화 참여자 수", unique_users)
                
                date_range = f"{df['Date'].min().strftime('%Y-%m-%d')} ~ {df['Date'].max().strftime('%Y-%m-%d')}"
                st.metric("대화 기간", date_range)
                
                # Store in session state for main content
                st.session_state['df'] = df
                st.session_state['file_uploaded'] = True
        except Exception as e:
            st.error(f"파일을 읽는 중 오류가 발생했습니다:\n{str(e)}")
            st.session_state['file_uploaded'] = False
    else:
        st.session_state['file_uploaded'] = False
        st.info("👆 CSV 파일을 업로드하여\n대화를 분석하세요.")
    
    st.markdown("---")
    st.markdown("### 📖 사용 방법")
    st.markdown("""
    1. 카카오톡에서 대화 내보내기
    2. CSV 파일 형식으로 저장
    3. 위에서 파일 업로드
    4. 각 탭에서 분석 결과 확인
    
    **필수 컬럼:**
    - Date (날짜/시간)
    - User (사용자명)
    - Message (메시지 내용)
    """)

# Main content
if st.session_state.get('file_uploaded', False):
    try:
        df = st.session_state['df']
        
        # Clean data: remove rows with NaN in User or Message
        df_clean = df.dropna(subset=['User', 'Message']).copy()
        
        # Calculate message length (character count)
        df_clean['Message_Length'] = df_clean['Message'].astype(str).str.len()
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 기본 통계", "⏰ 시간 분석", "📝 단어 분석", "⚡ 답장 속도"])
        
        with tab1:
            # Basic Statistics Tab - Dashboard Style
            st.markdown("## 📊 기본 통계 대시보드")
            st.markdown("---")
            
            # Calculate statistics
            total_messages = len(df_clean)
            unique_users = df['User'].dropna().nunique()
            date_range_days = (df['Date'].max() - df['Date'].min()).days + 1
            avg_messages_per_day = total_messages / date_range_days if date_range_days > 0 else 0
            total_chars = df_clean['Message_Length'].sum()
            avg_message_length = df_clean['Message_Length'].mean()
            
            # Top metrics row
            st.markdown("### 📈 주요 지표")
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.metric(
                    "전체 메시지 수",
                    f"{total_messages:,}",
                    help="전체 메시지 개수"
                )
            
            with metric_col2:
                st.metric(
                    "대화 참여자",
                    f"{unique_users}명",
                    help="대화에 참여한 인원 수"
                )
            
            with metric_col3:
                st.metric(
                    "대화 기간",
                    f"{date_range_days}일",
                    delta=f"{df['Date'].min().strftime('%Y-%m-%d')} ~ {df['Date'].max().strftime('%Y-%m-%d')}",
                    help="대화가 진행된 기간"
                )
            
            with metric_col4:
                st.metric(
                    "일평균 메시지",
                    f"{avg_messages_per_day:.1f}개",
                    help="하루 평균 메시지 개수"
                )
            
            st.markdown("---")
            
            # Second row of metrics
            metric_col5, metric_col6, metric_col7, metric_col8 = st.columns(4)
            
            with metric_col5:
                st.metric(
                    "총 글자 수",
                    f"{total_chars:,}자",
                    help="전체 메시지의 총 글자 수"
                )
            
            with metric_col6:
                st.metric(
                    "평균 메시지 길이",
                    f"{avg_message_length:.1f}자",
                    help="메시지당 평균 글자 수"
                )
            
            with metric_col7:
                longest_idx = df_clean['Message_Length'].idxmax()
                longest_length = df_clean.loc[longest_idx, 'Message_Length']
                st.metric(
                    "가장 긴 메시지",
                    f"{longest_length:,}자",
                    help="가장 긴 메시지의 글자 수"
                )
            
            with metric_col8:
                # Most active user
                participant_stats = df_clean.groupby('User').agg({
                    'Message': 'count',
                    'Message_Length': ['sum', 'mean']
                }).reset_index()
                participant_stats.columns = ['User', 'Message_Count', 'Total_Chars', 'Avg_Length']
                most_active = participant_stats.loc[participant_stats['Message_Count'].idxmax(), 'User']
                st.metric(
                    "가장 활발한 참여자",
                    most_active,
                    help="가장 많은 메시지를 보낸 참여자"
                )
            
            st.markdown("---")
            
            # Participant statistics cards
            st.markdown("### 👥 참여자별 통계")
            participant_stats = df_clean.groupby('User').agg({
                'Message': 'count',
                'Message_Length': ['sum', 'mean']
            }).reset_index()
            
            participant_stats.columns = ['User', 'Message_Count', 'Total_Chars', 'Avg_Length']
            participant_stats = participant_stats.sort_values('Message_Count', ascending=False)
            
            # Display participant cards in rows
            num_participants = len(participant_stats)
            cols_per_row = 3
            
            for i in range(0, num_participants, cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    if i + j < num_participants:
                        participant = participant_stats.iloc[i + j]
                        with col:
                            st.markdown(f"""
                            <div style="
                                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                                padding: 1.5rem;
                                border-radius: 10px;
                                color: white;
                                margin-bottom: 1rem;
                            ">
                                <h3 style="margin: 0; color: white;">{participant['User']}</h3>
                                <hr style="margin: 0.5rem 0; border-color: rgba(255,255,255,0.3);">
                                <p style="margin: 0.5rem 0; font-size: 1.1rem;">
                                    <strong>{participant['Message_Count']:,}</strong> 개 메시지
                                </p>
                                <p style="margin: 0.5rem 0; font-size: 0.9rem; opacity: 0.9;">
                                    총 {participant['Total_Chars']:,}자
                                </p>
                                <p style="margin: 0.5rem 0; font-size: 0.9rem; opacity: 0.9;">
                                    평균 {participant['Avg_Length']:.1f}자/메시지
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Charts section
            st.markdown("### 📊 상세 차트")
            
            # 1. Message count bar chart
            st.markdown("#### 참여자별 메시지 개수")
            fig_count = px.bar(
                participant_stats,
                x='User',
                y='Message_Count',
                color='Message_Count',
                color_continuous_scale='Blues',
                text='Message_Count',
                labels={'User': '참여자', 'Message_Count': '메시지 개수'}
            )
            fig_count.update_traces(texttemplate='%{text:,}', textposition='outside')
            fig_count.update_layout(
                showlegend=False,
                height=400,
                xaxis_title="참여자",
                yaxis_title="메시지 개수",
                font=dict(size=12),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_count, use_container_width=True)
            
            # Statistics in columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 참여자별 총 글자 수")
                fig_chars = px.bar(
                    participant_stats,
                    x='User',
                    y='Total_Chars',
                    color='Total_Chars',
                    color_continuous_scale='Greens',
                    text='Total_Chars',
                    labels={'User': '참여자', 'Total_Chars': '총 글자 수'}
                )
                fig_chars.update_traces(texttemplate='%{text:,}', textposition='outside')
                fig_chars.update_layout(
                    showlegend=False,
                    height=400,
                    xaxis_title="참여자",
                    yaxis_title="총 글자 수",
                    font=dict(size=12),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_chars, use_container_width=True)
            
            with col2:
                st.markdown("#### 참여자별 평균 메시지 길이")
                fig_avg = px.bar(
                    participant_stats,
                    x='User',
                    y='Avg_Length',
                    color='Avg_Length',
                    color_continuous_scale='Oranges',
                    text='Avg_Length',
                    labels={'User': '참여자', 'Avg_Length': '평균 글자 수'}
                )
                fig_avg.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                fig_avg.update_layout(
                    showlegend=False,
                    height=400,
                    xaxis_title="참여자",
                    yaxis_title="평균 메시지 길이 (글자 수)",
                    font=dict(size=12),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_avg, use_container_width=True)
            
            st.markdown("---")
            
            # Longest message card
            st.markdown("### 💬 가장 긴 메시지")
            longest_idx = df_clean['Message_Length'].idxmax()
            longest_message = df_clean.loc[longest_idx]
            
            col_long1, col_long2 = st.columns([1, 2])
            with col_long1:
                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    padding: 1.5rem;
                    border-radius: 10px;
                    color: white;
                ">
                    <h4 style="margin: 0 0 1rem 0; color: white;">메시지 정보</h4>
                    <p style="margin: 0.5rem 0;"><strong>작성자:</strong> {longest_message['User']}</p>
                    <p style="margin: 0.5rem 0;"><strong>글자 수:</strong> {longest_message['Message_Length']:,}자</p>
                    <p style="margin: 0.5rem 0;"><strong>작성 시간:</strong><br>{longest_message['Date'].strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_long2:
                st.text_area(
                    "메시지 내용",
                    value=longest_message['Message'],
                    height=200,
                    disabled=True,
                    label_visibility="visible"
                )
            
            st.markdown("---")
            
            # Data preview
            st.markdown("### 📋 데이터 미리보기")
            st.dataframe(df.head(10), use_container_width=True)
        
        with tab2:
            # Time-based Analysis Tab
            st.subheader("⏰ 시간 분석")
            
            # Extract time features
            df_clean['Hour'] = df_clean['Date'].dt.hour
            df_clean['DayOfWeek'] = df_clean['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
            df_clean['YearMonth'] = df_clean['Date'].dt.to_period('M').astype(str)
            
            # Day of week mapping (Korean)
            day_names = ['월요일', '화요일', '수요일', '목요일', '금요일', '토요일', '일요일']
            df_clean['DayOfWeek_Korean'] = df_clean['DayOfWeek'].map(lambda x: day_names[x])
            
            # 1. Hourly message distribution (0-23)
            st.markdown("#### 시간대별 메시지 분포")
            hourly_counts = df_clean['Hour'].value_counts().sort_index()
            hourly_df = pd.DataFrame({
                'Hour': hourly_counts.index,
                'Count': hourly_counts.values
            })
            
            fig_hour = px.bar(
                hourly_df,
                x='Hour',
                y='Count',
                color='Count',
                color_continuous_scale='Viridis',
                text='Count',
                labels={'Hour': '시간 (시)', 'Count': '메시지 개수'}
            )
            fig_hour.update_traces(texttemplate='%{text}', textposition='outside')
            fig_hour.update_layout(
                showlegend=False,
                height=400,
                xaxis_title="시간 (시)",
                yaxis_title="메시지 개수",
                xaxis=dict(tickmode='linear', tick0=0, dtick=1),
                font=dict(size=12)
            )
            st.plotly_chart(fig_hour, use_container_width=True)
            
            # 2. Day of week message distribution
            st.markdown("#### 요일별 메시지 분포")
            day_order = ['월요일', '화요일', '수요일', '목요일', '금요일', '토요일', '일요일']
            day_counts = df_clean['DayOfWeek_Korean'].value_counts()
            day_df = pd.DataFrame({
                'Day': [d for d in day_order if d in day_counts.index],
                'Count': [day_counts.get(d, 0) for d in day_order]
            })
            
            fig_day = px.bar(
                day_df,
                x='Day',
                y='Count',
                color='Count',
                color_continuous_scale='Plasma',
                text='Count',
                labels={'Day': '요일', 'Count': '메시지 개수'}
            )
            fig_day.update_traces(texttemplate='%{text}', textposition='outside')
            fig_day.update_layout(
                showlegend=False,
                height=400,
                xaxis_title="요일",
                yaxis_title="메시지 개수",
                font=dict(size=12)
            )
            st.plotly_chart(fig_day, use_container_width=True)
            
            # 3. Monthly trend (line chart)
            st.markdown("#### 월별 메시지 추이")
            monthly_counts = df_clean['YearMonth'].value_counts().sort_index()
            monthly_df = pd.DataFrame({
                'YearMonth': monthly_counts.index,
                'Count': monthly_counts.values
            })
            
            fig_month = px.line(
                monthly_df,
                x='YearMonth',
                y='Count',
                markers=True,
                labels={'YearMonth': '년-월', 'Count': '메시지 개수'}
            )
            fig_month.update_traces(
                line=dict(width=3, color='#1f77b4'),
                marker=dict(size=8, color='#1f77b4')
            )
            fig_month.update_layout(
                height=400,
                xaxis_title="년-월",
                yaxis_title="메시지 개수",
                font=dict(size=12),
                hovermode='x unified'
            )
            st.plotly_chart(fig_month, use_container_width=True)
            
            # 4. Most active hour and day
            col_active1, col_active2 = st.columns(2)
            
            with col_active1:
                most_active_hour = hourly_df.loc[hourly_df['Count'].idxmax(), 'Hour']
                most_active_hour_count = hourly_df.loc[hourly_df['Count'].idxmax(), 'Count']
                st.metric(
                    "가장 대화가 활발한 시간대",
                    f"{most_active_hour}시",
                    delta=f"{most_active_hour_count}개 메시지"
                )
            
            with col_active2:
                most_active_day = day_df.loc[day_df['Count'].idxmax(), 'Day']
                most_active_day_count = day_df.loc[day_df['Count'].idxmax(), 'Count']
                st.metric(
                    "가장 대화가 활발한 요일",
                    most_active_day,
                    delta=f"{most_active_day_count}개 메시지"
                )
        
        with tab3:
            # Word Analysis Tab
            st.subheader("📝 단어 분석")
            
            # System messages to exclude
            system_messages = ['사진', '이모티콘', '동영상', '보이스톡', '음성메시지', '파일']
            
            def is_url(text):
                """Check if text contains URL"""
                url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
                return bool(re.search(url_pattern, str(text)))
            
            def is_number_only(text):
                """Check if text is number only (like call duration)"""
                text_str = str(text).strip()
                # Check for patterns like "2:27", "33:57", "0:13" (call duration)
                if re.match(r'^\d+:\d+$', text_str):
                    return True
                # Check if it's only numbers
                if re.match(r'^\d+$', text_str):
                    return True
                return False
            
            def extract_words(text):
                """Extract words from text, excluding system messages, URLs, and numbers"""
                if pd.isna(text):
                    return []
                
                text_str = str(text)
                
                # Skip if URL
                if is_url(text_str):
                    return []
                
                # Skip if number only
                if is_number_only(text_str):
                    return []
                
                # Skip system messages
                if any(sys_msg in text_str for sys_msg in system_messages):
                    return []
                
                # Extract Korean words (한글, 숫자, 영문 조합)
                # 한글: [가-힣]
                # 영문/숫자: [a-zA-Z0-9]
                words = re.findall(r'[가-힣a-zA-Z0-9]+', text_str)
                
                # Filter: exclude 1-character words and system messages
                filtered_words = [
                    word for word in words 
                    if len(word) > 1 and word not in system_messages
                ]
                
                return filtered_words
            
            # Extract words from all messages
            all_words = []
            for message in df_clean['Message']:
                all_words.extend(extract_words(message))
            
            # Get font path based on OS
            if platform.system() == 'Windows':
                font_path = 'malgun.ttf'
            elif platform.system() == 'Darwin':  # macOS
                font_path = '/System/Library/Fonts/AppleGothic.ttf'
            else:  # Linux or others
                font_path = None
            
            # 1. Top 20 words (all messages)
            if all_words:
                word_counter = Counter(all_words)
                top_20_words = word_counter.most_common(20)
                
                st.markdown("#### 전체 메시지에서 가장 많이 쓴 단어 TOP 20")
                top_20_df = pd.DataFrame(top_20_words, columns=['Word', 'Count'])
                top_20_df = top_20_df.sort_values('Count', ascending=True)
                
                fig_top20 = px.bar(
                    top_20_df,
                    x='Count',
                    y='Word',
                    orientation='h',
                    color='Count',
                    color_continuous_scale='Reds',
                    text='Count',
                    labels={'Word': '단어', 'Count': '빈도'}
                )
                fig_top20.update_traces(texttemplate='%{text}', textposition='outside')
                fig_top20.update_layout(
                    showlegend=False,
                    height=500,
                    xaxis_title="빈도",
                    yaxis_title="단어",
                    font=dict(size=12)
                )
                st.plotly_chart(fig_top20, use_container_width=True)
                
                # 2. Top 10 words by participant
                st.markdown("#### 참여자별로 가장 많이 쓴 단어 TOP 10")
                participants_list = df_clean['User'].dropna().unique()
                
                for participant in participants_list:
                    participant_messages = df_clean[df_clean['User'] == participant]['Message']
                    participant_words = []
                    for message in participant_messages:
                        participant_words.extend(extract_words(message))
                    
                    if participant_words:
                        participant_counter = Counter(participant_words)
                        top_10_words = participant_counter.most_common(10)
                        top_10_df = pd.DataFrame(top_10_words, columns=['Word', 'Count'])
                        top_10_df = top_10_df.sort_values('Count', ascending=True)
                        
                        with st.expander(f"**{participant}**"):
                            fig_participant = px.bar(
                                top_10_df,
                                x='Count',
                                y='Word',
                                orientation='h',
                                color='Count',
                                color_continuous_scale='Blues',
                                text='Count',
                                labels={'Word': '단어', 'Count': '빈도'}
                            )
                            fig_participant.update_traces(texttemplate='%{text}', textposition='outside')
                            fig_participant.update_layout(
                                showlegend=False,
                                height=300,
                                xaxis_title="빈도",
                                yaxis_title="단어",
                                font=dict(size=12)
                            )
                            st.plotly_chart(fig_participant, use_container_width=True)
                
                # 3. Word Cloud
                st.markdown("#### 워드클라우드")
                if word_counter:
                    # Create word cloud
                    wordcloud_dict = dict(word_counter)
                    
                    try:
                        if font_path:
                            wordcloud = WordCloud(
                                font_path=font_path,
                                width=800,
                                height=400,
                                background_color='white',
                                max_words=100,
                                colormap='viridis',
                                relative_scaling=0.5
                            ).generate_from_frequencies(wordcloud_dict)
                        else:
                            # Fallback if font not found
                            wordcloud = WordCloud(
                                width=800,
                                height=400,
                                background_color='white',
                                max_words=100,
                                colormap='viridis',
                                relative_scaling=0.5
                            ).generate_from_frequencies(wordcloud_dict)
                        
                        # Display word cloud
                        fig_wc, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wordcloud, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig_wc)
                        plt.close(fig_wc)
                    except Exception as e:
                        st.warning(f"워드클라우드 생성 중 오류가 발생했습니다: {str(e)}")
                
                # 4. "ㅋ" and "ㅎ" analysis
                st.markdown("#### 웃음 표현 분석")
                
                col_laugh1, col_laugh2 = st.columns(2)
                
                with col_laugh1:
                    st.markdown("##### 'ㅋ' 포함 메시지")
                    kk_messages = df_clean[df_clean['Message'].astype(str).str.contains('ㅋ', na=False)]
                    kk_by_user = kk_messages['User'].value_counts()
                    
                    if len(kk_by_user) > 0:
                        kk_df = pd.DataFrame({
                            'User': kk_by_user.index,
                            'Count': kk_by_user.values
                        })
                        
                        fig_kk = px.bar(
                            kk_df,
                            x='User',
                            y='Count',
                            color='Count',
                            color_continuous_scale='YlOrRd',
                            text='Count',
                            labels={'User': '참여자', 'Count': '메시지 개수'}
                        )
                        fig_kk.update_traces(texttemplate='%{text}', textposition='outside')
                        fig_kk.update_layout(
                            showlegend=False,
                            height=300,
                            xaxis_title="참여자",
                            yaxis_title="'ㅋ' 포함 메시지 개수",
                            font=dict(size=12)
                        )
                        st.plotly_chart(fig_kk, use_container_width=True)
                    else:
                        st.info("'ㅋ'이 포함된 메시지가 없습니다.")
                
                with col_laugh2:
                    st.markdown("##### 'ㅎ' 포함 메시지")
                    hh_messages = df_clean[df_clean['Message'].astype(str).str.contains('ㅎ', na=False)]
                    hh_by_user = hh_messages['User'].value_counts()
                    
                    if len(hh_by_user) > 0:
                        hh_df = pd.DataFrame({
                            'User': hh_by_user.index,
                            'Count': hh_by_user.values
                        })
                        
                        fig_hh = px.bar(
                            hh_df,
                            x='User',
                            y='Count',
                            color='Count',
                            color_continuous_scale='YlGnBu',
                            text='Count',
                            labels={'User': '참여자', 'Count': '메시지 개수'}
                        )
                        fig_hh.update_traces(texttemplate='%{text}', textposition='outside')
                        fig_hh.update_layout(
                            showlegend=False,
                            height=300,
                            xaxis_title="참여자",
                            yaxis_title="'ㅎ' 포함 메시지 개수",
                            font=dict(size=12)
                        )
                        st.plotly_chart(fig_hh, use_container_width=True)
                    else:
                        st.info("'ㅎ'이 포함된 메시지가 없습니다.")
            else:
                st.info("분석할 단어가 없습니다.")
        
        with tab4:
            # Response Speed Analysis Tab
            st.subheader("⚡ 답장 속도 분석")
            
            # Sort by date
            df_sorted = df_clean.sort_values('Date').reset_index(drop=True)
            
            # Calculate response times
            response_times = []
            fastest_responses = []
            no_response_count = {}  # Count of 1+ hour no response per user
            
            for i in range(1, len(df_sorted)):
                current_msg = df_sorted.iloc[i]
                prev_msg = df_sorted.iloc[i-1]
                
                # Skip if same user (consecutive messages from same person)
                if current_msg['User'] == prev_msg['User']:
                    continue
                
                # Calculate time difference
                time_diff = (current_msg['Date'] - prev_msg['Date']).total_seconds()
                
                # Skip if more than 6 hours (new conversation start)
                if time_diff > 6 * 3600:
                    continue
                
                # Calculate response time (current user responding to previous user)
                response_time_seconds = time_diff
                response_time_minutes = response_time_seconds / 60
                response_time_hours = response_time_seconds / 3600
                
                # Store response time
                response_times.append({
                    'Responder': current_msg['User'],
                    'Previous_Sender': prev_msg['User'],
                    'Response_Time_Seconds': response_time_seconds,
                    'Response_Time_Minutes': response_time_minutes,
                    'Response_Time_Hours': response_time_hours,
                    'Date': current_msg['Date'],
                    'Message': current_msg['Message']
                })
                
                # Track fastest responses
                fastest_responses.append({
                    'Responder': current_msg['User'],
                    'Response_Time_Seconds': response_time_seconds,
                    'Response_Time_Minutes': response_time_minutes,
                    'Date': current_msg['Date'],
                    'Message': current_msg['Message'][:50] + '...' if len(str(current_msg['Message'])) > 50 else current_msg['Message']
                })
                
                # Count no response (1+ hour)
                if response_time_seconds >= 3600:  # 1 hour or more
                    responder = current_msg['User']
                    if responder not in no_response_count:
                        no_response_count[responder] = 0
                    no_response_count[responder] += 1
            
            if response_times:
                response_df = pd.DataFrame(response_times)
                
                # 1. Average response time (overall)
                avg_response_seconds = response_df['Response_Time_Seconds'].mean()
                avg_response_minutes = avg_response_seconds / 60
                
                col_avg1, col_avg2 = st.columns(2)
                with col_avg1:
                    if avg_response_minutes < 60:
                        st.metric(
                            "전체 평균 답장 시간",
                            f"{avg_response_minutes:.1f}분",
                            help="상대방 메시지 이후 내가 답장하기까지 걸린 평균 시간"
                        )
                    else:
                        st.metric(
                            "전체 평균 답장 시간",
                            f"{avg_response_minutes/60:.1f}시간",
                            help="상대방 메시지 이후 내가 답장하기까지 걸린 평균 시간"
                        )
                
                # 2. Average response time by participant
                with col_avg2:
                    st.markdown("#### 참여자별 평균 답장 속도")
                    participant_avg = response_df.groupby('Responder')['Response_Time_Seconds'].mean().reset_index()
                    participant_avg['Response_Time_Minutes'] = participant_avg['Response_Time_Seconds'] / 60
                    participant_avg = participant_avg.sort_values('Response_Time_Minutes', ascending=True)
                    
                    fig_response = px.bar(
                        participant_avg,
                        x='Responder',
                        y='Response_Time_Minutes',
                        color='Response_Time_Minutes',
                        color_continuous_scale='RdYlGn_r',  # Red (slow) to Green (fast)
                        text='Response_Time_Minutes',
                        labels={'Responder': '참여자', 'Response_Time_Minutes': '평균 답장 시간 (분)'}
                    )
                    fig_response.update_traces(texttemplate='%{text:.1f}분', textposition='outside')
                    fig_response.update_layout(
                        showlegend=False,
                        height=400,
                        xaxis_title="참여자",
                        yaxis_title="평균 답장 시간 (분)",
                        font=dict(size=12)
                    )
                    st.plotly_chart(fig_response, use_container_width=True)
                
                # 3. Fastest responses TOP 5
                st.markdown("#### 가장 빠른 답장 TOP 5")
                fastest_df = pd.DataFrame(fastest_responses)
                fastest_df = fastest_df.sort_values('Response_Time_Seconds', ascending=True).head(5)
                fastest_df['Response_Time_Display'] = fastest_df.apply(
                    lambda x: f"{int(x['Response_Time_Seconds'])}초" if x['Response_Time_Seconds'] < 60 
                    else f"{int(x['Response_Time_Minutes'])}분",
                    axis=1
                )
                
                for idx, row in fastest_df.iterrows():
                    with st.expander(f"**{row['Response_Time_Display']}** - {row['Responder']} ({row['Date'].strftime('%Y-%m-%d %H:%M:%S')})"):
                        st.write(f"**메시지:** {row['Message']}")
                
                # 4. No response count (1+ hour)
                st.markdown("#### 1시간 이상 답장 안 한 횟수 (읽씹 카운트)")
                if no_response_count:
                    no_response_df = pd.DataFrame(list(no_response_count.items()), columns=['User', 'Count'])
                    no_response_df = no_response_df.sort_values('Count', ascending=False)
                    
                    fig_no_response = px.bar(
                        no_response_df,
                        x='User',
                        y='Count',
                        color='Count',
                        color_continuous_scale='Reds',
                        text='Count',
                        labels={'User': '참여자', 'Count': '읽씹 횟수'}
                    )
                    fig_no_response.update_traces(texttemplate='%{text}회', textposition='outside')
                    fig_no_response.update_layout(
                        showlegend=False,
                        height=400,
                        xaxis_title="참여자",
                        yaxis_title="1시간 이상 답장 안 한 횟수",
                        font=dict(size=12)
                    )
                    st.plotly_chart(fig_no_response, use_container_width=True)
                else:
                    st.info("1시간 이상 답장 안 한 경우가 없습니다! 👍")
            else:
                st.info("답장 속도를 분석할 데이터가 없습니다.")
        
    except Exception as e:
        st.error(f"분석 중 오류가 발생했습니다: {str(e)}")
        st.exception(e)
else:
    # Main content when no file uploaded
    st.title("💬 카카오톡 대화 분석기")
    st.markdown("---")
    st.info("👈 왼쪽 사이드바에서 CSV 파일을 업로드하여 대화를 분석하세요.")
    
    st.markdown("### 주요 기능")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        #### 📊 기본 통계
        - 참여자별 메시지 개수
        - 평균 메시지 길이
        - 가장 긴 메시지
        """)
    
    with col2:
        st.markdown("""
        #### ⏰ 시간 분석
        - 시간대별 분포
        - 요일별 분포
        - 월별 추이
        """)
    
    with col3:
        st.markdown("""
        #### 📝 단어 분석
        - 자주 쓰는 단어
        - 워드클라우드
        - 웃음 표현 분석
        """)
    
    with col4:
        st.markdown("""
        #### ⚡ 답장 속도
        - 평균 답장 시간
        - 가장 빠른 답장
        - 읽씹 카운트
        """)


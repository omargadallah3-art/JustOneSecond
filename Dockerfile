FROM nginx:alpine
RUN rm /etc/nginx/conf.d/default.conf && \
    sed -i 's|/run/nginx.pid|/tmp/nginx.pid|g' /etc/nginx/nginx.conf && \
    chmod -R 777 /var/cache/nginx /var/log/nginx /etc/nginx/conf.d
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html styles.css core.js main.js model.onnx face_landmarker.task /usr/share/nginx/html/
EXPOSE 10000
CMD ["/bin/sh", "-c", "sed -i \"s/listen [0-9]*;/listen ${PORT:-10000};/g\" /etc/nginx/conf.d/default.conf && exec nginx -g 'daemon off;'"]
